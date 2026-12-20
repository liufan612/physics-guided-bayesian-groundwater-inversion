"""Zero-leakage 120/30 -> 150 forward-surrogate and 3-scenario hard-BC ablations.

Run with python -B on the reference RTX 5060. Set MF6_EXE or put mf6 on PATH.
Uses the exact frozen 120/30/150/15 split and training-only normalization stats
from exp_diag_clean_20261219/frozen.json. Zero test-set peeking.
"""
from __future__ import annotations

import concurrent.futures
import csv
import datetime
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

ARCHIVE = Path(__file__).resolve().parent
WORK = ARCHIVE.parent
ROOT = WORK.parents[1]
OUT = ROOT / "runs" / ARCHIVE.name
DIAG = WORK / "exp_diag_clean_20261219"
AC = ROOT / "R3" / "exp_ac"
REL = ROOT / "WR_rebuild"
DATA = REL / "outputs" / "mf6_highcontrast_physics_surrogate"
MF6 = Path(os.environ.get("MF6_EXE") or shutil.which("mf6") or "mf6")
FIG_IN = AC / "block_c_inputs" / "figure8_learned"

sys.path[:0] = [str(REL / "scripts"), str(ROOT / "R3" / "exp_b")]

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.infer.autoguide import AutoDiagonalNormal
from pyro.infer.autoguide.initialization import init_to_median

import run_mf6_pilot_experiments as m
from run_forward_surrogate_baselines import make_model
from hard_boundary import HardBCUNet

torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

DEVICE = torch.device("cuda:0")
SEED = 20260625
REPS = (50, 105, 160)
CFG = m.Config(**json.loads((DATA / "config.json").read_text(encoding="utf-8-sig")))
CFG.pde_warmup_epochs = 20
assert (CFG.seed, CFG.lr, CFG.batch_size, CFG.lam_pde, CFG.lam_bc) == (SEED, 0.0008, 3, 1e-5, 0.2)


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def note(*args):
    print(now(), *args, flush=True)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def metrics(truth: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    t = np.asarray(truth, float)
    p = np.asarray(pred, float)
    assert t.shape == p.shape and np.isfinite(t + p).all()
    mse = float(np.mean((t - p) ** 2))
    return float(np.sqrt(mse)), float(1.0 - mse / float(np.var(t)))


def load_frozen():
    f = json.loads((DIAG / "frozen.json").read_text(encoding="utf-8-sig"))
    F_ids = list(f["F"])
    V_ids = list(f["V"])
    T_ids = list(f["T"])
    TEST_ids = list(f["held_out"])
    assert len(F_ids) == 120 and len(V_ids) == 30 and len(T_ids) == 150 and len(TEST_ids) == 15
    assert sorted(F_ids + V_ids) == sorted(T_ids)
    assert not (set(T_ids) & set(TEST_ids))
    return F_ids, V_ids, T_ids, TEST_ids


def load_dataset():
    with np.load(DATA / "data/mf6_pilot_dataset.npz", allow_pickle=False) as a:
        assert np.array_equal(a["case_id"], np.arange(165))
        return {k: a[k].copy() for k in ("x", "logk", "head", "case_id", "scenario", "split")}


def compute_stats(ds, ids: list[int]) -> dict:
    x = ds["x"][ids]
    h = ds["head"][ids]
    k = ds["logk"][ids]
    np.testing.assert_array_equal(x[:, 0], k)
    return dict(
        x_mean=x.mean(axis=(0, 2, 3)).tolist(),
        x_std=(x.std(axis=(0, 2, 3)) + 1e-6).tolist(),
        head_mean=float(h.mean()),
        head_std=float(h.std() + 1e-6),
        logk_mean=float(k.mean()),
        logk_std=float(k.std() + 1e-6),
    )


def make_loader(ds, ids: list[int], stats: dict, batch_size: int, shuffle: bool):
    return DataLoader(m.ArrayDataset(ds["x"][ids], ds["head"][ids], stats), batch_size=batch_size, shuffle=shuffle)


def build_net(spec: dict, stats: dict) -> torch.nn.Module:
    if spec["hard_bc"]:
        return HardBCUNet(stats, base=CFG.base_channels).to(DEVICE)
    return make_model(spec["arch"], CFG.base_channels).to(DEVICE)


@torch.no_grad()
def eval_loader(net: torch.nn.Module, loader: DataLoader, stats: dict):
    net.eval()
    rms, pdes, bcs = [], [], []
    for x, y in loader:
        x = x.to(DEVICE)
        out = net(x)
        pred_raw = out[:, 0].cpu().numpy() * stats["head_std"] + stats["head_mean"]
        true_raw = y[:, 0].cpu().numpy() * stats["head_std"] + stats["head_mean"]
        rms.extend(np.sqrt(np.mean((pred_raw - true_raw) ** 2, axis=(1, 2))).tolist())
        pdes.append(float(m.pde_residual_loss(out, x, stats, CFG).item()))
        bcs.append(float(m.boundary_condition_loss(out, x, stats).item()))
    r, p, c = float(np.mean(rms)), float(np.mean(pdes)), float(np.mean(bcs))
    return dict(rmse=r, pde=p, bc=c, composite=r + 5e-4 * p + 0.2 * c, pde_only_comp=r + 5e-4 * p)


def fit_one_stage(spec: dict, ds, fit_ids: list[int], val_ids: list[int] | None, epochs: int, tag: str):
    sel = val_ids is not None
    stats = compute_stats(ds, fit_ids)
    m.set_seed(SEED)
    net = build_net(spec, stats)
    opt = torch.optim.AdamW(net.parameters(), lr=CFG.lr, weight_decay=1e-4)
    train_ld = make_loader(ds, fit_ids, stats, batch_size=CFG.batch_size, shuffle=True)
    val_ld = make_loader(ds, val_ids, stats, batch_size=CFG.batch_size, shuffle=False) if sel else None

    lam_pde = float(spec["lam_pde"])
    lam_bc = float(spec["lam_bc"])
    use_physics = (lam_pde > 0.0) or (lam_bc > 0.0)
    min_sel_epoch = 101 if use_physics else 1
    sel_key = spec["sel_key"]

    best = float("inf")
    choice = None
    history = []
    t0 = time.perf_counter()

    for e in range(1, epochs + 1):
        if use_physics:
            f = 0.0 if e <= 20 else (0.5 * (1.0 - np.cos(np.pi * (e - 20) / 80.0)) if e <= 100 else 1.0)
        else:
            f = 0.0
        net.train()
        losses = []
        for x, y in train_ld:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = net(x)
            loss = F.mse_loss(pred, y)
            if f > 0.0:
                phys = 0.0
                if lam_pde > 0.0:
                    phys = phys + m.pde_residual_loss(pred, x, stats, CFG)
                if lam_bc > 0.0:
                    phys = phys + lam_bc * m.boundary_condition_loss(pred, x, stats)
                loss = loss + (f * lam_pde) * phys
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))

        row = dict(epoch=e, factor=float(f), train_loss=float(np.mean(losses)))
        if sel:
            row.update(eval_loader(net, val_ld, stats))
        assert all(np.isfinite(v) for v in row.values())
        history.append(row)

        if (sel and e >= min_sel_epoch and row[sel_key] < best) or ((not sel) and e == epochs):
            if sel:
                best = row[sel_key]
            choice = dict(
                **row,
                name=spec["name"],
                arch=spec["arch"],
                hard_bc=spec["hard_bc"],
                lam_pde=lam_pde,
                lam_bc=lam_bc,
                sel_key=sel_key,
                stats=stats,
                fit_ids=fit_ids,
                validation_ids=val_ids if sel else [],
                seed=SEED,
                frozen=now(),
                elapsed_s=round(time.perf_counter() - t0, 2),
            )
            ckpt_path = ARCHIVE / "checkpoints" / f"{tag}.pt"
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(model=net.state_dict(), **choice), ckpt_path)

        if e in (1, 21, 101, epochs) or e % 40 == 0:
            note(tag, f"ep={e}/{epochs}", {k: round(v, 5) for k, v in row.items() if k != "epoch"}, f"{time.perf_counter()-t0:.1f}s")

    write_csv(ARCHIVE / "history" / f"{tag}.csv", history)
    write_json(ARCHIVE / "history" / f"{tag}.json", choice)
    note("DONE", tag, "selected_epoch=", choice["epoch"], "elapsed=", choice["elapsed_s"])
    return choice


@torch.no_grad()
def evaluate_test_per_case(name: str, label: str, net: torch.nn.Module, stats: dict, ds, test_ids: list[int]):
    net.eval()
    loader = make_loader(ds, test_ids, stats, batch_size=1, shuffle=False)
    rows = []
    for pos, (x, y) in enumerate(loader):
        cid = int(test_ids[pos])
        x = x.to(DEVICE)
        pred = net(x)
        pred_raw = pred[0, 0].cpu().numpy() * stats["head_std"] + stats["head_mean"]
        true_raw = y[0, 0].cpu().numpy() * stats["head_std"] + stats["head_mean"]
        rmse, r2 = metrics(true_raw, pred_raw)
        pde = float(m.pde_residual_loss(pred, x, stats, CFG).item())
        bc = float(m.boundary_condition_loss(pred, x, stats).item())
        rows.append(
            dict(
                name=name,
                method=label,
                case_id=cid,
                scenario=str(ds["scenario"][cid]),
                head_rmse=rmse,
                head_r2=r2,
                pde_residual=pde,
                bc_loss=bc,
            )
        )
    return rows


def load_trained_surrogate(ckpt_path: Path, arch: str, hard_bc: bool):
    saved = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    stats = saved["stats"]
    if hard_bc:
        net = HardBCUNet(stats, base=CFG.base_channels).to(DEVICE)
    else:
        net = make_model(arch, CFG.base_channels).to(DEVICE)
    net.load_state_dict(saved["model"])
    net.eval().requires_grad_(False)
    return net, stats, saved


def reconstruct_test_stresses(ds, test_ids: list[int]):
    g = np.random.default_rng(SEED)
    out = {}
    for i in range(165):
        logk = m.sample_logk(CFG.scenarios[i // 55], CFG, g).astype("f")
        left = m.make_left_boundary(CFG, g).astype("f")
        r, w, q = m.sample_source_sink_field(CFG, g)
        if i in test_ids:
            np.testing.assert_array_equal(m.build_input(logk, left, q, CFG), ds["x"][i])
            out[i] = (left, r, w, logk, ds["head"][i].astype("f"))
    return out


def _mf6_worker(args):
    ws_str, logk, left, r, w = args
    ws = Path(ws_str)
    if (ws / "gwf_case.hds").is_file() and (ws / "mfsim.lst").is_file():
        lst = (ws / "mfsim.lst").read_bytes().lower()
        if b"normal termination" in lst and b"failed to converge" not in lst:
            with m.flopy.utils.HeadFile(str(ws / "gwf_case.hds")) as fp:
                heads = fp.get_data(kstpkper=(0, 0))[0].astype("f")
            return ws_str, heads, True
    heads = m.run_mf6_case(logk, left, r, w, CFG, MF6, ws).astype("f")
    lst = (ws / "mfsim.lst").read_bytes().lower()
    ok = (b"normal termination" in lst) and (b"failed to converge" not in lst) and bool(np.isfinite(heads).all())
    return ws_str, heads, ok


def run_svi_512(net: torch.nn.Module, stats: dict, ins: dict, prior_mu: np.ndarray, basis_t: torch.Tensor, eig_t: torch.Tensor, seed: int):
    pyro.clear_param_store()
    m.set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    rank = 64
    rho = 0.18
    scales = rho * torch.sqrt(torch.clamp(eig_t, min=1e-8)) / torch.sqrt(torch.sum(eig_t) + 1e-8)
    basis_flat = basis_t.view(rank, -1)  # (64, 22500)
    mu_t = torch.as_tensor(prior_mu, dtype=torch.float32, device=DEVICE).view(-1)
    x_other = torch.as_tensor(ins["x_other"], dtype=torch.float32, device=DEVICE)  # (5, 150, 150)

    x_mean = torch.as_tensor(stats["x_mean"], dtype=torch.float32, device=DEVICE).view(1, 6, 1, 1)
    x_std = torch.as_tensor(stats["x_std"], dtype=torch.float32, device=DEVICE).view(1, 6, 1, 1)
    h_mean = float(stats["head_mean"])
    h_std = float(stats["head_std"])

    k_pts = ins["k_points"]
    h_pts = ins["head_points"]
    k_idx = torch.as_tensor(k_pts[:, 0] * 150 + k_pts[:, 1], dtype=torch.long, device=DEVICE)
    h_idx = torch.as_tensor(h_pts[:, 0] * 150 + h_pts[:, 1], dtype=torch.long, device=DEVICE)
    y_k = torch.as_tensor(ins["k_values"], dtype=torch.float32, device=DEVICE)
    y_h = torch.as_tensor(ins["head_values"], dtype=torch.float32, device=DEVICE)

    def forward_fields(z_batch: torch.Tensor):
        # z_batch: (B, 64)
        logk = (mu_t[None, :] + (z_batch * scales[None, :]) @ basis_flat).view(-1, 1, 150, 150)
        other = x_other[None, ...].expand(z_batch.shape[0], -1, -1, -1)
        x_in = torch.cat([logk, other], dim=1)
        x_norm = (x_in - x_mean) / x_std
        h_pred = net(x_norm)[:, 0] * h_std + h_mean  # (B, 150, 150)
        return logk[:, 0], h_pred

    def model():
        z = pyro.sample("z", dist.Normal(torch.zeros(rank, device=DEVICE), torch.ones(rank, device=DEVICE)).to_event(1))
        logk, h_pred = forward_fields(z[None, :])
        k_hat = logk.view(-1)[k_idx]
        h_hat = h_pred.view(-1)[h_idx]
        pyro.sample("obs_k", dist.Normal(k_hat, 0.20).to_event(1), obs=y_k)
        pyro.sample("obs_h", dist.Normal(h_hat, 0.30).to_event(1), obs=y_h)

    guide = AutoDiagonalNormal(model, init_loc_fn=init_to_median)
    svi = SVI(model, guide, pyro.optim.Adam({"lr": 0.035}), loss=Trace_ELBO())

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(500):
        svi.step()
    torch.cuda.synchronize()
    svi_s = time.perf_counter() - t0

    with torch.no_grad():
        loc = guide.loc.detach()
        scale = guide.scale.detach()
        g = torch.Generator(device=DEVICE).manual_seed(seed + 100003)
        eps = torch.randn((512, rank), generator=g, device=DEVICE)
        z_draws = loc[None, :] + eps * scale[None, :]
        k_list, h_list = [], []
        for s in range(0, 512, 32):
            kd, hd = forward_fields(z_draws[s : s + 32])
            k_list.append(kd.cpu().numpy())
            h_list.append(hd.cpu().numpy())
        k_draws = np.concatenate(k_list, axis=0)
        h_draws = np.concatenate(h_list, axis=0)

    return dict(svi_s=svi_s, z_draws=z_draws.cpu().numpy(), k_draws=k_draws, h_draws=h_draws)


def main():
    assert "RTX 5060" in torch.cuda.get_device_name()
    note("START zero-leakage ablations", torch.__version__, torch.cuda.get_device_name())
    F_ids, V_ids, T_ids, TEST_ids = load_frozen()
    ds = load_dataset()

    # ------------------------------------------------------------------
    # PART 1: Train 5 zero-leakage models (120/30 selection -> 150 refit)
    # ------------------------------------------------------------------
    specs = [
        dict(name="CNN", label="CNN", arch="cnn", hard_bc=False, lam_pde=0.0, lam_bc=0.0, sel_key="rmse"),
        dict(name="EncoderDecoder", label="Encoder-Decoder", arch="encoder_decoder", hard_bc=False, lam_pde=0.0, lam_bc=0.0, sel_key="rmse"),
        dict(name="UNet_data", label="U-Net", arch="unet", hard_bc=False, lam_pde=0.0, lam_bc=0.0, sel_key="rmse"),
        dict(name="UNet_PDE_only", label="PI-U-Net", arch="unet", hard_bc=False, lam_pde=CFG.lam_pde, lam_bc=0.0, sel_key="pde_only_comp"),
        dict(name="PI_UNet_hard_BC", label="PI-U-Net (hard BC)", arch="unet", hard_bc=True, lam_pde=CFG.lam_pde, lam_bc=CFG.lam_bc, sel_key="composite"),
    ]

    trained_meta = {}
    for spec in specs:
        name = spec["name"]
        sel_json = ARCHIVE / "history" / f"{name}_120.json"
        refit_pt = ARCHIVE / "checkpoints" / f"{name}_150.pt"
        refit_json = ARCHIVE / "history" / f"{name}_150.json"
        if sel_json.is_file():
            sel = json.loads(sel_json.read_text(encoding="utf-8"))
            note("REUSE selection", name, "epoch=", sel["epoch"])
        else:
            sel = fit_one_stage(spec, ds, F_ids, V_ids, epochs=220, tag=f"{name}_120")

        if refit_pt.is_file() and refit_json.is_file():
            refit = json.loads(refit_json.read_text(encoding="utf-8"))
            note("REUSE refit", name, "epoch=", refit["epoch"])
        else:
            refit = fit_one_stage(spec, ds, T_ids, None, epochs=int(sel["epoch"]), tag=f"{name}_150")

        trained_meta[name] = dict(selected=sel, refit=refit)

    # Evaluate all 4 forward-ablation models + main forward150 (ep144) + hard-BC on the 15 held-out cases
    all_case_rows = []
    for spec in specs[:4]:
        net, stats, _ = load_trained_surrogate(ARCHIVE / "checkpoints" / f"{spec['name']}_150.pt", spec["arch"], spec["hard_bc"])
        all_case_rows.extend(evaluate_test_per_case(spec["name"], spec["label"], net, stats, ds, TEST_ids))

    # Also evaluate main forward150 (ep144) & PI_UNet_hard_BC on the same 15 test cases for full audit
    main_net, main_stats, main_saved = load_trained_surrogate(DIAG / "forward150.pt", "unet", False)
    assert int(main_saved["epoch"]) == 144
    extra_rows = evaluate_test_per_case("PI_UNet_PDE_BC_ep144", "PI-U-Net (ep144)", main_net, main_stats, ds, TEST_ids)
    hard_net, hard_stats, _ = load_trained_surrogate(ARCHIVE / "checkpoints" / "PI_UNet_hard_BC_150.pt", "unet", True)
    extra_rows.extend(evaluate_test_per_case("PI_UNet_hard_BC", "PI-U-Net (hard BC)", hard_net, hard_stats, ds, TEST_ids))

    write_csv(OUT / "forward_ablation_cases.csv", all_case_rows + extra_rows)

    # Scenario summary (exact schema of forward_surrogate_4method_scenario_summary.csv)
    scen_rows = []
    for scen in ("mixed", "smooth", "stripe"):
        for spec in specs[:4]:
            sub = [r for r in all_case_rows if r["method"] == spec["label"] and r["scenario"] == scen]
            assert len(sub) == 5
            scen_rows.append(
                dict(
                    method=spec["label"],
                    scenario=scen,
                    n=5,
                    head_rmse_mean=float(np.mean([r["head_rmse"] for r in sub])),
                    head_rmse_std=float(np.std([r["head_rmse"] for r in sub], ddof=1)),
                    head_r2_mean=float(np.mean([r["head_r2"] for r in sub])),
                    pde_residual_mean=float(np.mean([r["pde_residual"] for r in sub])),
                    pde_residual_std=float(np.std([r["pde_residual"] for r in sub], ddof=1)),
                    bc_loss_mean=float(np.mean([r["bc_loss"] for r in sub])),
                )
            )
    write_csv(OUT / "forward_ablation_scenario.csv", scen_rows)

    # Pooled summary + PDE fold ratios
    ratios = {}
    for scen in ("smooth", "mixed", "stripe"):
        u = next(r for r in scen_rows if r["method"] == "U-Net" and r["scenario"] == scen)
        p = next(r for r in scen_rows if r["method"] == "PI-U-Net" and r["scenario"] == scen)
        ratios[scen] = dict(
            unet_rmse=u["head_rmse_mean"],
            pi_rmse=p["head_rmse_mean"],
            unet_pde=u["pde_residual_mean"],
            pi_pde=p["pde_residual_mean"],
            pde_fold_reduction=u["pde_residual_mean"] / p["pde_residual_mean"],
        )
    pooled = {}
    for label in ("CNN", "Encoder-Decoder", "U-Net", "PI-U-Net", "PI-U-Net (ep144)", "PI-U-Net (hard BC)"):
        sub = [r for r in (all_case_rows + extra_rows) if r["method"] == label]
        pooled[label] = dict(
            n=len(sub),
            head_rmse_mean=float(np.mean([r["head_rmse"] for r in sub])),
            head_r2_mean=float(np.mean([r["head_r2"] for r in sub])),
            pde_residual_mean=float(np.mean([r["pde_residual"] for r in sub])),
            bc_loss_mean=float(np.mean([r["bc_loss"] for r in sub])),
        )
    pooled_fold = pooled["U-Net"]["pde_residual_mean"] / pooled["PI-U-Net"]["pde_residual_mean"]
    pooled_fold_ep144 = pooled["U-Net"]["pde_residual_mean"] / pooled["PI-U-Net (ep144)"]["pde_residual_mean"]

    fwd_summary = dict(
        timestamp=now(),
        protocol="120/30 internal validation -> 150 training refit -> 15 blind held-out cases",
        selected_epochs={k: int(v["selected"]["epoch"]) for k, v in trained_meta.items()},
        scenario_pde_ratios=ratios,
        pooled_pde_fold_pde_only=pooled_fold,
        pooled_pde_fold_ep144=pooled_fold_ep144,
        pooled=pooled,
    )
    write_json(OUT / "forward_ablation_summary.json", fwd_summary)
    note("FORWARD ABLATION SUMMARY:", json.dumps(fwd_summary["selected_epochs"]), "folds:", {k: round(v["pde_fold_reduction"], 2) for k, v in ratios.items()}, "pooled_pde_only:", round(pooled_fold, 2), "pooled_ep144:", round(pooled_fold_ep144, 2))

    # ------------------------------------------------------------------
    # PART 2: Zero-leakage 3-scenario Hard-BC ablation (512 SVI + 64 MF6 draws)
    # ------------------------------------------------------------------
    note("START Part 2: 3-scenario zero-leakage hard-BC SVI + 64-draw MODFLOW 6")
    stresses = reconstruct_test_stresses(ds, TEST_ids)
    prior_npz = np.load(DIAG / "prior_predictions150.npz", allow_pickle=False)
    assert list(prior_npz["table2_ids"]) == list(REPS)
    basis_npz = np.load(FIG_IN / f"basis_{SEED}_lc12.npz", allow_pickle=False)
    basis_t = torch.as_tensor(basis_npz["basis"], dtype=torch.float32, device=DEVICE)
    eig_t = torch.as_tensor(basis_npz["eigenvalues"], dtype=torch.float32, device=DEVICE)

    data_net, data_stats, _ = load_trained_surrogate(ARCHIVE / "checkpoints" / "UNet_data_150.pt", "unet", False)
    surrogates = [
        ("data", data_net, data_stats, int(trained_meta["UNet_data"]["selected"]["epoch"])),
        ("soft", main_net, main_stats, 144),
        ("hard", hard_net, hard_stats, int(trained_meta["PI_UNet_hard_BC"]["selected"]["epoch"])),
    ]

    svi_cache = {}
    mf6_jobs = []
    draw_idx = np.linspace(0, 511, 64, dtype=int)
    assert len(np.unique(draw_idx)) == 64

    for cid in REPS:
        ins = dict(np.load(FIG_IN / f"input_{cid:04d}.npz", allow_pickle=False))
        prior_mu = prior_npz["table2"][REPS.index(cid)]
        left, r_fld, w_fld, true_logk, true_h = stresses[cid]
        np.testing.assert_allclose(ins["true"], true_logk, atol=1e-6)
        np.testing.assert_allclose(ins["head_true"], true_h, atol=1e-6)
        svi_seed = SEED + 10 * cid + 231 + 300 + 1

        for mname, net, st, ep in surrogates:
            npz_path = OUT / "hardbc_svi" / f"case{cid}_{mname}.npz"
            if npz_path.is_file():
                res = dict(np.load(npz_path, allow_pickle=False))
                res["svi_s"] = float(res["svi_s"])
            else:
                res = run_svi_512(net, st, ins, prior_mu, basis_t, eig_t, svi_seed)
                npz_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(npz_path, svi_s=res["svi_s"], z_draws=res["z_draws"], k_draws=res["k_draws"], h_draws=res["h_draws"])
            svi_cache[(cid, mname)] = (res, ins, ep)
            k_mean = res["k_draws"].mean(axis=0).astype("f")
            ws_mean = OUT / "mf6_runs" / f"case{cid}_{mname}_mean"
            mf6_jobs.append((str(ws_mean), k_mean, left, r_fld, w_fld))
            for k_pos, d_i in enumerate(draw_idx):
                ws_d = OUT / "mf6_runs" / f"case{cid}_{mname}_d{k_pos:02d}"
                mf6_jobs.append((str(ws_d), res["k_draws"][d_i].astype("f"), left, r_fld, w_fld))
            note("SVI done", f"case={cid}", mname, f"ep={ep}", f"s={res['svi_s']:.2f}", f"lnK_rmse={metrics(true_logk, k_mean)[0]:.4f}")

    note(f"Launching {len(mf6_jobs)} MODFLOW 6 runs across 10 workers...")
    t_mf = time.perf_counter()
    mf6_results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        for done_n, (ws_str, heads, ok) in enumerate(ex.map(_mf6_worker, mf6_jobs), 1):
            assert ok, f"MF6 failed: {ws_str}"
            mf6_results[ws_str] = heads
            if done_n % 65 == 0 or done_n == len(mf6_jobs):
                note(f"MF6 progress {done_n}/{len(mf6_jobs)} ({time.perf_counter()-t_mf:.1f}s)")

    hardbc_rows = []
    for cid in REPS:
        scen = str(ds["scenario"][cid])
        left, _, _, true_logk, true_h = stresses[cid]
        for mname, _, _, ep in surrogates:
            res, ins, _ = svi_cache[(cid, mname)]
            k_draws = res["k_draws"]
            h_draws = res["h_draws"]
            k_mean = k_draws.mean(axis=0)
            h_mean = h_draws.mean(axis=0)

            mean_k_rmse, mean_k_r2 = metrics(true_logk, k_mean)
            surr_h_rmse, surr_h_r2 = metrics(true_h, h_mean)

            # Equal-tail 95% coverage (matching hardbc_3case.csv)
            k_lo, k_hi = np.quantile(k_draws, [0.025, 0.975], axis=0)
            h_lo, h_hi = np.quantile(h_draws, [0.025, 0.975], axis=0)
            k_cov = float(np.mean((true_logk >= k_lo) & (true_logk <= k_hi)))
            h_cov = float(np.mean((true_h >= h_lo) & (true_h <= h_hi)))

            # Prescribed-head boundary error of surrogate at mean
            left_err = h_mean[:, 0] - left
            right_err = h_mean[:, -1] - float(CFG.right_head)
            bc_err = np.concatenate([left_err, right_err])
            chd_max_abs = float(np.max(np.abs(bc_err)))
            chd_rmse = float(np.sqrt(np.mean(bc_err ** 2)))

            # MODFLOW 6 at mean ln K
            mf6_mean_h = mf6_results[str(OUT / "mf6_runs" / f"case{cid}_{mname}_mean")]
            mf6_mean_rmse, mf6_mean_r2 = metrics(true_h, mf6_mean_h)

            # MODFLOW 6 across 64 paired draws
            mf6_stack = np.stack([mf6_results[str(OUT / "mf6_runs" / f"case{cid}_{mname}_d{k_pos:02d}")] for k_pos in range(64)], axis=0)
            surr_sub = h_draws[draw_idx]
            draw_discrepancies = np.sqrt(np.mean((surr_sub - mf6_stack) ** 2, axis=(1, 2)))
            draw_mf6_rmses = np.sqrt(np.mean((mf6_stack - true_h[None, :, :]) ** 2, axis=(1, 2)))
            mf6_lo, mf6_hi = np.quantile(mf6_stack, [0.025, 0.975], axis=0)
            mf6_cov = float(np.mean((true_h >= mf6_lo) & (true_h <= mf6_hi)))
            mf6_ens_rmse, mf6_ens_r2 = metrics(true_h, mf6_stack.mean(axis=0))

            row = dict(
                case_id=cid,
                scenario=scen,
                method=mname,
                epoch=ep,
                svi_draws=512,
                svi_steps=500,
                svi_s=float(res["svi_s"]),
                mean_lnK_rmse=mean_k_rmse,
                mean_lnK_r2=mean_k_r2,
                lnK_coverage95=k_cov,
                surrogate_head_rmse_m=surr_h_rmse,
                surrogate_head_r2=surr_h_r2,
                chd_max_abs_m=chd_max_abs,
                chd_rmse_m=chd_rmse,
                head_coverage95=h_cov,
                mf6_draws=64,
                discrepancy_mean_m=float(np.mean(draw_discrepancies)),
                discrepancy_sd_m=float(np.std(draw_discrepancies, ddof=1)),
                mf6_at_mean_lnK_rmse_m=mf6_mean_rmse,
                mf6_at_mean_lnK_r2=mf6_mean_r2,
                mf6_ens_head_rmse_m=mf6_ens_rmse,
                mf6_ens_head_r2=mf6_ens_r2,
                mf6_draw_rmse_mean_m=float(np.mean(draw_mf6_rmses)),
                mf6_head_coverage95=mf6_cov,
            )
            hardbc_rows.append(row)

    write_csv(OUT / "hardbc_clean_3case.csv", hardbc_rows)

    # Summary stats
    max_k_delta = 0.0
    by_case_summary = {}
    for cid in REPS:
        sub = {r["method"]: r for r in hardbc_rows if r["case_id"] == cid}
        ks = [sub[k]["mean_lnK_rmse"] for k in ("data", "soft", "hard")]
        max_k_delta = max(max_k_delta, max(ks) - min(ks))
        by_case_summary[str(cid)] = {
            k: dict(
                discrepancy_m=round(sub[k]["discrepancy_mean_m"], 4),
                lnK_rmse=round(sub[k]["mean_lnK_rmse"], 4),
                head_cov_pct=round(100 * sub[k]["head_coverage95"], 2),
                mf6_mean_rmse_m=round(sub[k]["mf6_at_mean_lnK_rmse_m"], 4),
                mf6_cov_pct=round(100 * sub[k]["mf6_head_coverage95"], 2),
                chd_max_abs_m=round(sub[k]["chd_max_abs_m"], 6),
            )
            for k in ("data", "soft", "hard")
        }

    hardbc_summary = dict(
        timestamp=now(),
        protocol="120/30 internal validation -> 150 training refit -> 512 SVI draws -> 64 paired MODFLOW 6 draws per case/method",
        total_mf6_draw_evals=576,
        total_mf6_all_evals=585,
        epochs=dict(data=trained_meta["UNet_data"]["selected"]["epoch"], soft=144, hard=trained_meta["PI_UNet_hard_BC"]["selected"]["epoch"]),
        max_lnK_rmse_spread_across_variants=max_k_delta,
        by_case=by_case_summary,
    )
    write_json(OUT / "hardbc_clean_summary.json", hardbc_summary)
    note("HARDBC CLEAN SUMMARY:", json.dumps(hardbc_summary, indent=2))
    note("ALL DONE!")


if __name__ == "__main__":
    main()
