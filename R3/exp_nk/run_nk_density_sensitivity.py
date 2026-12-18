"""R3. Vary the number of direct ln K observations in Block A1.

Use python -B -u on this file with a CUDA device.
All writes are local to exp_nk. The frozen model, observations and KLE are read-only.
The problem loader, CUDA graph, guide, posterior propagation and scoring below
follow ../exp_ac/run_block_a_coverage_and_sensitivity.py. A local copy of these
routines avoids running that module's cache setup in exp_ac. Target's K buffers
and the likelihood split use the actual prefix length, without padding.
"""
from __future__ import annotations

import argparse
import csv
from itertools import product
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "runs"
OUT.mkdir(exist_ok=True)
BLOCK = HERE.parent / "exp_ac"
ARCHIVED = BLOCK / "block_a_inputs"
INPUTS = OUT / "nk_inputs"
FIELDS = OUT / "nk_fields"
CACHE = OUT / ".cache"
CACHE.mkdir(exist_ok=True)
for var in ("MPLCONFIGDIR", "CUDA_CACHE_PATH", "TORCH_HOME", "TORCHINDUCTOR_CACHE_DIR",
            "XDG_CACHE_HOME", "TEMP", "TMP", "TMPDIR"):
    os.environ[var] = str(CACHE)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
RELEASE = ROOT / "WR_rebuild"
SOURCE = RELEASE / "outputs/mf6_highcontrast_physics_surrogate"
sys.path.insert(0, str(RELEASE / "scripts"))

import numpy as np
import torch
import pyro
import pyro.distributions as dist
from pyro.infer.autoguide import AutoDiagonalNormal
from pyro.infer.autoguide.initialization import init_to_median
import run_mf6_pilot_experiments as pilot
import run_svi_sparse_head_prior_experiment as sparse

DEVICE = torch.device("cuda:0")
OBS_SEED = 20260926
SEEDS = (20260927, 20260928, 20260929)
REPS = (50, 105, 160)
SCENARIOS = ("smooth", "mixed", "stripe")
IDS = tuple(b + i for b in REPS for i in range(5))
STEPS, DRAWS, RANK = 500, 200, 64
NK = (40, 100, 231)
HEADS = (0, 300)
RHOS = (.18, 1.)
CELLS = 22500
BASIS_FILE = f"basis_{OBS_SEED}_lc12.npz"
N_FITS = len(IDS) * len(NK) * len(RHOS) * len(HEADS) * len(SEEDS)
METRICS = ("k_rmse", "k_r2", "head_rmse", "head_r2", "k_sd", "coverage95_pct", "qcoverage95_pct")
IMPROVEMENTS = ("k_rmse_reduction_pct", "head_rmse_reduction_pct", "head_mse_skill")


def save_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)
                            + "\n", encoding="utf-8")


def rel(p):
    return Path(p).relative_to(OUT).as_posix()


def save_npz(path, **values):
    with path.with_suffix(".part").open("wb") as f:
        np.savez(f, **values)
    path.with_suffix(".part").replace(path)


def cuda(x):
    return torch.as_tensor(x, device=DEVICE)


def cpu(x):
    return x.detach().cpu().numpy()


def load_problem():
    if not torch.cuda.is_available():
        raise RuntimeError("This protocol requires a CUDA GPU.")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg = pilot.make_config("journal_highcontrast_train")
    cfg.kl_rank, cfg.kl_length_scale, cfg.seed = RANK, 12., OBS_SEED
    cfg.svi_steps, cfg.posterior_samples = STEPS, DRAWS
    cfg.residual_scale, cfg.logk_noise, cfg.head_noise = .18, .20, .30
    data = pilot.load_dataset_from_dir(SOURCE)
    original_stats = dict(data["stats"])  # normalizers used when the inverse net was trained
    pilot.ensure_train_normalization_stats(data)  # modifies this in-memory copy only
    assert data["stats"]["normalization_fit_split"] == "train"
    stats = sparse.load_surrogate_stats(SOURCE, DEVICE)
    assert len(stats["x_mean"]) == len(stats["x_std"]) == data["x"].shape[1] == 6
    for key in ("x_mean", "x_std", "head_mean", "head_std", "logk_mean", "logk_std"):
        np.testing.assert_allclose(original_stats[key], stats[key], rtol=1e-7)
    model, _ = pilot.load_surrogate(data, cfg, SOURCE)
    model.to(DEVICE).eval().requires_grad_(False)
    train = data["split"] == "train"
    assert train.sum() == 150 and cfg.kl_n_inducing == 900
    train_mean = float(data["logk"][train].mean(dtype=np.float64))
    np.testing.assert_allclose(data["stats"]["logk_mean"], train_mean, atol=2e-6)
    assert tuple(np.flatnonzero(data["split"] == "eval")) == IDS
    assert tuple(data["case_id"][list(IDS)]) == IDS
    assert tuple(data["scenario"][list(IDS)].astype(str)) == tuple(s for s in SCENARIOS for i in range(5))
    assert data["head"].shape == data["logk"].shape == (165, 150, 150)
    meta = dict(dataset=str(SOURCE.relative_to(ROOT) / "data/mf6_pilot_dataset.npz"),
                checkpoint="checkpoints/mf6_pilot_unet.pt",
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                python=sys.version.split()[0], pyro=pyro.__version__, numpy=np.__version__,
                normalization="release ensure_train_normalization_stats in memory; forward uses frozen checkpoint stats",
                checkpoint_stats=stats, training_cases=int(train.sum()), train_mean=train_mean,
                train_sd=float(data["logk"][train].std(dtype=np.float64)), cases=IDS, grid=[150, 150],
                n_k_obs=NK, rank=RANK, n_inducing=cfg.kl_n_inducing, common_design_seed=OBS_SEED,
                scale="rho * sqrt(eigenvalue) / sqrt(sum(eigenvalues))",
                common_layout="default_rng(20260926 + 1009 * case_position), 231 K then 900 nested heads",
                svi="AutoDiagonalNormal, one pathwise Trace ELBO particle, Adam lr=0.035, 500 updates, 200 draws",
                precision="float32 forward and fitting, float64 metric reductions",
                timing="CUDA synchronized wall seconds, warm, fit and posterior field propagation through mean/SD and K quantiles, excluding setup, scores and I/O")
    print(meta["gpu"], "training-only mean", train_mean, "frozen normalization", stats["logk_mean"], flush=True)
    return data, cfg, model, stats, meta


class Target:
    """Static device buffers let all fits of the same shape reuse one captured GPU step."""
    def __init__(self, model, stats, nk, nh):
        self.nk = nk
        self.model, self.nh = model, nh
        self.xm = cuda(np.array(stats["x_mean"], np.float32))[:, None, None]
        self.xs = cuda(np.array(stats["x_std"], np.float32))[:, None, None]
        self.hm, self.hs = stats["head_mean"], stats["head_std"]
        self.other = torch.zeros((5, 150, 150), device=DEVICE)
        self.mu = torch.zeros(22500, device=DEVICE)
        self.basis = torch.zeros((64, 22500), device=DEVICE)
        self.scale = torch.ones(64, device=DEVICE)
        self.ki = torch.zeros(self.nk, dtype=torch.long, device=DEVICE)
        self.hi = torch.zeros(nh, dtype=torch.long, device=DEVICE)
        self.y = torch.zeros(self.nk + nh, device=DEVICE)
        self.sigma = torch.ones_like(self.y)
        self.k_basis = torch.zeros((64, self.nk), device=DEVICE)
        self.k_mu = torch.zeros(self.nk, device=DEVICE)

    @torch.no_grad()
    def set_data(self, ins, mu, basis, rho=.18, alpha=1.):
        assert len(ins["k_points"]) == len(ins["k_values"]) == self.nk
        b, v = basis
        self.basis.copy_(b)
        self.scale.copy_(rho * v.clamp_min(1e-8).sqrt() / (v.sum() + 1e-8).sqrt())
        self.mu.copy_(cuda(mu).flatten())
        self.other.copy_((cuda(ins["x_other"]) - self.xm[1:]) / self.xs[1:])
        for idx, pts in [(self.ki, ins["k_points"]), (self.hi, ins["head_points"][:self.nh])]:
            idx.copy_(cuda(pts[:, 0] * 150 + pts[:, 1]))
        self.k_basis.copy_(self.basis[:, self.ki])
        self.k_mu.copy_(self.mu[self.ki])
        self.y[:self.nk].copy_(cuda(ins["k_values"]))
        self.y[self.nk:].copy_(cuda(ins["head_values"][:self.nh]))
        self.sigma[:self.nk].fill_(.20 * alpha)
        self.sigma[self.nk:].fill_(.30 * alpha)

    def head(self, k):
        x0 = (k.reshape(-1, 1, 150, 150) - self.xm[0]) / self.xs[0]
        x = torch.cat((x0, self.other.expand(len(k), -1, -1, -1)), dim=1)
        return (self.model(x)[:, 0] * self.hs + self.hm).flatten(1)

    def fields(self, z):
        k = self.mu + (z * self.scale) @ self.basis
        return k, self.head(k)

    def obs(self, z):
        if not self.nh:  # No head gradient. Propagate all draws through the network after fitting.
            return self.k_mu + (z * self.scale) @ self.k_basis
        k, h = self.fields(z)
        return torch.cat((k.index_select(1, self.ki), h.index_select(1, self.hi)), dim=1)

    @torch.no_grad()
    def summarize(self, z):
        parts = [self.fields(chunk) for chunk in z.split(20)]
        k, h = (torch.cat(t) for t in zip(*parts))
        lo, hi = torch.quantile(k, torch.tensor([.025, .975], device=DEVICE), dim=0)
        grid = dict(logk_mean=k.mean(0), logk_sd=k.std(0, correction=0), q025=lo, q975=hi,
                    head_mean=h.mean(0), head_sd=h.std(0, correction=0))
        return {key: val.view(150, 150) for key, val in grid.items()}


def capture_step(step):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        loss = step()
    return graph, loss


def reset_adam(opt):
    for state in opt.state.values():
        for value in state.values():
            value.zero_()


class SVIFit:
    """Exact one-sample pathwise ELBO. Trace differences avoid per-step CPU scalar extraction."""
    def __init__(self, target):
        self.t = target
        self.prior = dist.Normal(torch.zeros(RANK, device=DEVICE), torch.ones(RANK, device=DEVICE)).to_event(1)
        pyro.clear_param_store()
        self.guide = AutoDiagonalNormal(self.prob_model)
        self.guide()
        self.raw = self.guide.scale.unconstrained()
        self.scale_init = self.raw.detach().clone()
        self.opt = torch.optim.Adam(list(self.guide.parameters()), lr=.035, capturable=True, fused=True)
        with pyro.validation_enabled(False):
            self.graph, self.loss = capture_step(self.step)

    def prob_model(self):
        z = pyro.sample("z", self.prior)
        yhat = self.t.obs(z[None])[0]
        pyro.sample("obs", dist.Normal(yhat, self.t.sigma).to_event(1), obs=self.t.y)

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        q = pyro.poutine.trace(self.guide).get_trace()
        p = pyro.poutine.trace(pyro.poutine.replay(self.prob_model, trace=q)).get_trace()
        # All latent sites are fully reparameterized, with no score-function term.
        loss = q.log_prob_sum() - p.log_prob_sum()
        loss.backward()
        self.opt.step()
        return loss.detach()

    @torch.no_grad()
    def run(self, seed, draws=DRAWS, steps=STEPS):
        pyro.set_rng_seed(seed)
        self.guide.loc.copy_(init_to_median({"fn": self.prior}))
        self.raw.copy_(self.scale_init)
        reset_adam(self.opt)
        self.graph.replay()
        first = self.loss.clone()
        for _ in range(steps - 1):
            self.graph.replay()
        # Match the two preliminary guide traces in Pyro Predictive before the sequential draws.
        loc, scale = self.guide.loc, torch.nn.functional.softplus(self.raw)
        q = dist.Normal(loc, scale, validate_args=False)
        z = torch.stack([q.sample() for _ in range(draws + 2)][2:])
        return z, dict(loc=loc, scale=scale, loss_initial=first, loss_final=self.loss)


def timed(target, solve):
    torch.cuda.synchronize()
    start = time.perf_counter()
    z, diagnostics = solve()
    grids = target.summarize(z)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    values = {key: cpu(val) for key, val in dict(z=z, **grids, **diagnostics).items()}
    assert all(np.isfinite(a).all() for a in values.values())
    return values, elapsed


def field_scores(truth, mean):
    truth = truth.astype(np.float64)
    ss = np.sum((truth - mean) ** 2)
    return float(np.sqrt(ss / truth.size)), float(1 - ss / np.sum((truth - truth.mean()) ** 2))


def scores(ins, values):
    k, h = ins["true"], ins["head_true"]
    m, sd, lo, hi = [values[key].astype(np.float64) for key in ("logk_mean", "logk_sd", "q025", "q975")]
    kr, k2 = field_scores(k, m)
    hr, h2 = field_scores(h, values["head_mean"])
    hits = int((np.abs(k - m) <= 1.96 * sd).sum())
    qhits = int(((lo <= k) & (k <= hi)).sum())
    assert np.all(lo <= hi) and np.all(sd >= 0) and np.all(values["head_sd"] >= 0)
    return dict(coverage95_pct=100 * hits / k.size, qcoverage95_pct=100 * qhits / k.size,
                k_rmse=kr, k_r2=k2, k_sd=float(sd.mean()), width95=float(3.92 * sd.mean()),
                coverage95=hits / k.size, hits95=hits, qwidth95=float((hi - lo).mean()),
                qcoverage95=qhits / k.size, qhits95=qhits, cells=k.size, head_rmse=hr, head_r2=h2)


def avg(x):
    return float(np.mean(x, dtype=np.float64))


def sd(x):
    return float(np.std(x, dtype=np.float64, ddof=1)) if len(x) > 1 else None


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def input_path(cid):
    return INPUTS / f"input_{cid:04d}.npz"


def fit_path(cid, nk, rho, nh, seed):
    return FIELDS / f"c{cid:04d}_k{nk:03d}_rho{round(100*rho):03d}_h{nh:03d}_{seed}.npz"


def archived_case(cid, cfg, data=None):
    """Use the saved order verbatim. Reconstruct the full design only as a check."""
    ins = arrays(ARCHIVED / input_path(cid).name)
    pos = IDS.index(cid)
    assert int(ins["case_id"]) == cid and str(ins["scenario"]) == SCENARIOS[pos // 5]
    rng = np.random.default_rng(OBS_SEED + 1009 * pos)
    for key, count, truth in (("k", 231, "true"), ("head", 900, "head_true")):
        pts = ins[key + "_points"]
        np.testing.assert_array_equal(pts, pilot.choose_obs(cfg, rng, count))
        assert len(np.unique(pts, axis=0)) == count
        np.testing.assert_array_equal(ins[key + "_values"], ins[truth][tuple(pts.T)])
    if data is not None:
        np.testing.assert_array_equal(ins["true"], data["logk"][cid])
        np.testing.assert_array_equal(ins["head_true"], data["head"][cid])
        np.testing.assert_array_equal(ins["x_other"], data["x"][cid, 1:])
    for nk in NK:
        mu = pilot.idw_interpolate(ins["k_points"][:nk], ins["k_values"][:nk], cfg, power=2.)
        assert mu.shape == (150, 150) and np.isfinite(mu).all()
        np.testing.assert_allclose(mu[tuple(ins["k_points"][:nk].T)], ins["k_values"][:nk], atol=1.e-6)
        ins[f"idw_{nk}"] = mu
    np.testing.assert_array_equal(ins.pop("idw"), ins["idw_231"])
    # Retain the common 300-head prefix. The zero-head branch has zero head buffers.
    for key in ("head_points", "head_values"):
        ins[key] = ins[key][:300]
    return ins


def prepare_inputs(cfg, data):
    INPUTS.mkdir(exist_ok=True)
    a = arrays(ARCHIVED / BASIS_FILE)
    assert int(a["seed"]) == OBS_SEED and float(a["length"]) == 12.
    assert a["basis"].shape == (RANK, 150, 150) and a["eigenvalues"].shape == (RANK,)
    assert np.isfinite(a["basis"]).all() and (a["eigenvalues"] > 0).all()
    save_npz(INPUTS / BASIS_FILE, **a)
    layout = []
    for cid in IDS:
        ins = archived_case(cid, cfg, data)
        save_npz(input_path(cid), **ins)
        for key in ("k", "head"):
            for i, ((y, x), val) in enumerate(zip(ins[key + "_points"], ins[key + "_values"]), 1):
                layout.append(dict(case_id=cid, scenario=str(ins["scenario"]), stream=key,
                                   order_1based=i, row_0based=int(y), col_0based=int(x), value=float(val),
                                   **{f"used_k{n}": int(i <= n) if key == "k" else "" for n in NK},
                                   used_h300=1 if key == "head" else ""))
    save_csv("nk_observations.csv", layout)
    print("Verified the 15 archived streams, 45 IDWs, fixed heads and A1 basis.", flush=True)
    return cuda(a["basis"]).flatten(1), cuda(a["eigenvalues"])


def labels(cid, nk, rho, nh, seed):
    return dict(case_id=cid, scenario=SCENARIOS[IDS.index(cid)//5], method="joint", prior="idw",
                n_k_obs=nk, density_pct=100 * nk / CELLS, rho=rho, n_head_obs=nh, n_head_used=nh,
                seed=seed, fit_seed=seed + 37*cid + nh, rank=RANK, lc=12, sigma_k=.20,
                sigma_h=.30, steps=STEPS, lr=.035, draws=DRAWS)


def fit_record(spec, ins, path, v, elapsed):
    return dict(**spec, **scores(ins, v), loss_initial=float(v["loss_initial"]),
                loss_final=float(v["loss_final"]), seconds=elapsed, fields=rel(path))


def run_fits(resume=False):
    start = time.perf_counter()
    FIELDS.mkdir(exist_ok=True)
    data, cfg, model, stats, meta = load_problem()
    basis = prepare_inputs(cfg, data)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    meta.update(study="R3 nested direct conductivity observations", start=datetime.now().astimezone().isoformat(),
                checkpoint=(SOURCE / "checkpoints/mf6_pilot_unet.pt").relative_to(ROOT).as_posix(),
                archive_inputs="../exp_ac/block_a_inputs", basis=rel(INPUTS / BASIS_FILE),
                layout="First N_K of the archived 231 in order, first 300 of the archived 900 heads, no redraw or added noise",
                idw="ln K, inverse squared distance to up to 12 nearest observations in each prefix",
                seeds=SEEDS, fit_seed="seed + 37 * case_id + n_head_obs", n_head_obs=HEADS, rho=RHOS,
                lc=12, sigma_k=.20, sigma_h=.30, steps=STEPS, lr=.035, draws=DRAWS,
                coverage="All grid cells, inclusive mean +/- 1.96 population SD and empirical 2.5th to 97.5th percentiles, linear interpolation",
                planned_fits=N_FITS)
    write_json("nk_protocol.json", meta)
    fits = {(nk, nh): SVIFit(Target(model, stats, nk, nh)) for nk, nh in product(NK, HEADS)}
    rows, reused = [], 0
    for cid in IDS:
        case = arrays(input_path(cid))
        for nk, rho, nh in product(NK, RHOS, HEADS):
            ins = dict(case, k_points=case["k_points"][:nk], k_values=case["k_values"][:nk])
            fit = fits[nk, nh]
            fit.t.set_data(ins, ins[f"idw_{nk}"], basis, rho)
            np.testing.assert_array_equal(cpu(fit.t.y), np.r_[ins["k_values"], ins["head_values"][:nh]])
            np.testing.assert_array_equal(cpu(fit.t.sigma), np.r_[np.full(nk, .2), np.full(nh, .3)].astype("f4"))
            for seed in SEEDS:
                spec = labels(cid, nk, rho, nh, seed)
                path = fit_path(cid, nk, rho, nh, seed)
                if resume and path.is_file():
                    v = arrays(path)
                    assert all(v[key].item() == val for key, val in spec.items())
                    elapsed = float(v["seconds"])
                    reused += 1
                else:
                    v, elapsed = timed(fit.t, lambda: fit.run(spec["fit_seed"]))
                    save_npz(path, **spec, **v, seconds=elapsed)
                rows.append(fit_record(spec, ins, path, v, elapsed))
            if nh == 300:
                print(f"{len(rows):3d}/{N_FITS}  case {cid:03d}  N_K {nk:3d}  rho {rho:.2f}  "
                      f"head RMSE {avg([r['head_rmse'] for r in rows[-6:-3]]):.6f} -> "
                      f"{avg([r['head_rmse'] for r in rows[-3:]]):.6f}  "
                      f"{time.perf_counter()-start:.1f}s", flush=True)
        save_csv("nk_fits.csv", rows)
    assert len(rows) == N_FITS
    meta.update(end=datetime.now().astimezone().isoformat(), fits=len(rows),
                new_fits=len(rows)-reused, resumed_local_fits=reused,
                wall_seconds=time.perf_counter()-start, fit_seconds=sum(r["seconds"] for r in rows),
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
    write_json("nk_protocol.json", meta)
    print(f"Finished {len(rows)} fits in {meta['wall_seconds']:.1f}s.", flush=True)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_draws(v, mu, rho, basis, eigen):
    """Replay the 200 stored latent draws at the same 151 test cells as A1."""
    assert v["z"].shape == (DRAWS, RANK)
    assert v["loc"].shape == v["scale"].shape == (RANK,) and (v["scale"] > 0).all()
    for key in ("logk_mean", "logk_sd", "q025", "q975", "head_mean", "head_sd"):
        assert v[key].shape == (150, 150)
    assert all(np.isfinite(a).all() for a in v.values() if a.dtype.kind in "if")
    jj = np.linspace(0, CELLS-1, 151, dtype=int)
    scale = rho * np.sqrt(eigen.clip(min=1e-8)) / np.sqrt(eigen.sum() + 1e-8)
    k = mu.ravel()[jj] + (v["z"] * scale) @ basis.reshape(RANK, -1)[:, jj]
    lo, hi = np.quantile(k, [.025, .975], axis=0, method="linear")
    for name, x in zip(("logk_mean", "logk_sd", "q025", "q975"), (k.mean(0), k.std(0), lo, hi)):
        np.testing.assert_allclose(v[name].ravel()[jj], x, atol=3e-5, rtol=2e-5)


def verified_records(meta):
    """The published tables use metrics reread from the saved grids, checked against the fit log."""
    assert meta["fits"] == meta["planned_fits"] == N_FITS == 540
    assert meta["cases"] == list(IDS) and meta["seeds"] == list(SEEDS)
    assert meta["gpu"]
    a = arrays(INPUTS / BASIS_FILE)
    for name, val in arrays(ARCHIVED / BASIS_FILE).items():
        np.testing.assert_array_equal(a[name], val)
    cfg = pilot.make_config("journal_highcontrast_train")
    logged = read_csv(OUT / "nk_fits.csv")
    saved = {r["fields"]: r for r in logged}
    assert len(saved) == len(logged) == N_FITS
    rows = []
    for cid in IDS:
        ins = arrays(input_path(cid))
        for name, val in archived_case(cid, cfg).items():
            np.testing.assert_array_equal(ins[name], val)
        for nk, rho, nh, seed in product(NK, RHOS, HEADS, SEEDS):
            path = fit_path(cid, nk, rho, nh, seed)
            spec = labels(cid, nk, rho, nh, seed)
            v = arrays(path)
            assert all(v[key].item() == val for key, val in spec.items()), path
            check_draws(v, ins[f"idw_{nk}"], rho, a["basis"], a["eigenvalues"])
            row = fit_record(spec, ins, path, v, float(v["seconds"]))
            original = saved[rel(path)]
            assert row["seconds"] > 0 and row["cells"] == CELLS
            for key, value in row.items():
                if isinstance(value, str):
                    assert original[key] == value
                else:
                    assert abs(float(original[key]) - value) <= 1e-12, (path, key)
            rows.append(row)
    checks = dict(fits=len(rows), pairs=len(rows)//2, latent_draws=len(rows)*DRAWS,
                  archived_streams_verified=len(IDS), idw_priors_verified=len(IDS)*len(NK),
                  archive_basis_equal=True, idw_231_archive_equal=True,
                  grid_points_scored_per_fit=CELLS, cells_checked_per_interval_rule=len(rows)*CELLS,
                  latent_replay_cells_per_fit=151, field_metrics_match_fit_csv=True)
    return rows, checks


def compare_block_a(rows):
    """Quantify run-to-run differences separately. No reference value enters the new estimates."""
    refs = [r for r in read_csv(BLOCK / "block_a_fits.csv") if r["method"] == "joint"
            and int(r["n_head_obs"]) in HEADS and ((r["block"], r["setting"]) in
            (("A1", "baseline"), ("A3", "rho100")))]
    lookup = {(r["case_id"], r["rho"], r["n_head_obs"], r["seed"]): r for r in rows if r["n_k_obs"] == 231}
    diffs = []
    metrics = ("k_rmse", "k_r2", "head_rmse", "head_r2", "k_sd", "hits95", "qhits95")
    for ref in refs:
        key = (int(ref["case_id"]), float(ref["rho"]), int(ref["n_head_obs"]), int(ref["seed"]))
        r = lookup[key]
        assert r["prior"] == ref["prior"] == "idw"
        for name in ("fit_seed", "n_k_obs", "n_head_used", "sigma_k", "sigma_h", "lc", "steps", "draws"):
            assert r[name] == float(ref[name])
        out = dict(block=ref["block"], case_id=r["case_id"], rho=r["rho"], n_head_obs=r["n_head_obs"],
                   seed=r["seed"], fit_seed=r["fit_seed"], fields=r["fields"], reference=ref["fields"])
        for m in metrics:
            out["delta_"+m] = r[m] - float(ref[m])
        for m in ("hits95", "qhits95"):
            out["delta_"+m+"_pp"] = 100*out["delta_"+m]/CELLS
        diffs.append(out)
    assert len(set(r["fields"] for r in diffs)) == len(diffs) == 99
    info = {}
    for block, n in (("A1", 90), ("A3", 9)):
        subset = [r for r in diffs if r["block"] == block]
        assert len(subset) == n
        info[block] = dict(paired_fits=n,
                           max_abs_delta={k[6:]: max(abs(r[k]) for r in subset)
                                          for k in subset[0] if k.startswith("delta_")})
    save_csv("nk_block_a_check.csv", diffs)
    return info


def condition(nk, rho, group):
    return dict(scenario=group, n_k_obs=nk, density_pct=100*nk/CELLS, rho=rho)


def improvements(pairs):
    """Ratios of case means within a seed, computed before rounding or averaging seeds."""
    def values(prefix, nh):
        return np.array([r[f"{prefix}_rmse_{nh}"] for r in pairs], np.float64)
    k0, k1, h0, h1 = (values(p, nh) for p in ("k", "head") for nh in HEADS)
    assert min(k0.min(), h0.min()) > 0
    return dict(k_rmse_reduction_pct=float(100*(1-k1.mean()/k0.mean())),
                head_rmse_reduction_pct=float(100*(1-h1.mean()/h0.mean())),
                head_mse_skill=float(1-np.mean(h1*h1)/np.mean(h0*h0)))


BOTH = tuple(f"{metric}_{nh}" for metric in METRICS for nh in HEADS)


def seed_summary(label, items):
    assert len(items) == 3 and {r["seed"] for r in items} == set(SEEDS)
    out = dict(**label, n_seeds=len(items))
    for key in BOTH + IMPROVEMENTS:
        values = [r[key] for r in items]
        out[key] = avg(values)
        out[key+"_seed_sd"] = sd(values)
    return out


def aggregate(rows):
    index = {(r["case_id"], r["n_k_obs"], r["rho"], r["seed"], r["n_head_obs"]): r for r in rows}
    assert len(index) == len(rows) == N_FITS
    pairs, cases, seeds, groups = [], [], [], []
    for rho, nk in product(RHOS, NK):
        block = []
        for cid in IDS:
            label = dict(**condition(nk, rho, SCENARIOS[IDS.index(cid)//5]), case_id=cid)
            case_pairs = []
            for seed in SEEDS:
                pair = dict(**label, seed=seed)
                for nh in HEADS:
                    row = index[cid, nk, rho, seed, nh]
                    assert row["fit_seed"] == seed + 37*cid + nh
                    for k in METRICS + ("hits95", "qhits95", "fit_seed", "fields"):
                        pair[f"{k}_{nh}"] = row[k]
                pair.update(improvements([pair]))
                case_pairs.append(pair)
            cases.append(seed_summary(label, case_pairs))
            block.extend(case_pairs)
        pairs.extend(block)
        for scenario in ("pooled", *SCENARIOS):
            part = [r for r in block if scenario == "pooled" or scenario == r["scenario"]]
            count = 15 if scenario == "pooled" else 5
            label = dict(**condition(nk, rho, scenario), n_cases=count)
            estimates = []
            for seed in SEEDS:
                sample = [r for r in part if r["seed"] == seed]
                assert len(sample) == len({r["case_id"] for r in sample}) == count
                out = dict(**label, seed=seed)
                for k in BOTH:
                    out[k] = avg([r[k] for r in sample])
                for nh in HEADS:
                    out[f"head_mse_{nh}"] = avg([r[f"head_rmse_{nh}"]**2 for r in sample])
                out.update(improvements(sample))
                estimates.append(out)
            seeds.extend(estimates)
            group = seed_summary(label, estimates)
            # Also expose the single ratio after pooling all case-seed pairs for each statistic.
            for k, value in improvements(part).items():
                group[k+"_all_pairs_ratio"] = value
            group["cells_per_head_setting"] = len(part)*CELLS
            for nh in HEADS:
                for hit, name in (("hits95", "coverage95_pct"), ("qhits95", "qcoverage95_pct")):
                    hits = sum(r[f"{hit}_{nh}"] for r in part)
                    group[f"{hit}_{nh}"] = hits
                    assert abs(100*hits/(len(part)*CELLS) - group[f"{name}_{nh}"]) < 1e-12
            groups.append(group)
    assert (len(pairs), len(cases), len(seeds), len(groups)) == (270, 90, 72, 24)
    groups.sort(key=lambda r: (("pooled", *SCENARIOS).index(r["scenario"]), r["rho"], r["n_k_obs"]))
    return pairs, cases, seeds, groups


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(v) for v in values) + " |"
    return "\n".join([line(headers), line(["---"] + ["---:"]*(len(headers)-1)), *map(line, rows)])


def summarize():
    meta = json.loads((OUT / "nk_protocol.json").read_text(encoding="utf-8"))
    rows, checks = verified_records(meta)
    checks["block_a"] = compare_block_a(rows)
    pairs, cases, seeds, groups = aggregate(rows)
    counts = []
    for rho, nk in product(RHOS, NK):
        subset = [r for r in cases if r["rho"] == rho and r["n_k_obs"] == nk]
        assert len(subset) == len(IDS)
        counts.append(dict(rho=rho, n_k_obs=nk, n_cases=len(subset),
                           head=sum(r["head_rmse_300"] < r["head_rmse_0"] for r in subset),
                           ln_k=sum(r["k_rmse_300"] < r["k_rmse_0"] for r in subset)))
    checks["pooled_cases_with_lower_seed_mean_rmse"] = counts
    for name, items in [("nk_pairs", pairs), ("nk_per_case", cases),
                        ("nk_by_seed", seeds), ("nk_sensitivity_table", groups)]:
        save_csv(name + ".csv", items)
    result = dict(protocol=meta, verification=checks,
                  units="Head RMSE in m, ln K on natural-log scale, coverage and reduction in percent for _pct columns, skill and R2 dimensionless. Unsuffixed coverage95 and qcoverage95 in fits are fractions.",
                  aggregation=dict(endpoint="Equal-weight mean of per-case full-grid scores in each seed",
                                   reduction_pct="100 * (1 - mean_case(RMSE300) / mean_case(RMSE0)) for each seed",
                                   head_mse_skill="1 - mean_case(head_RMSE300 ** 2) / mean_case(head_RMSE0 ** 2) for each seed",
                                   reported="Mean of three seed estimates and sample SD with ddof=1",
                                   all_pairs_ratio="Secondary single ratio over the full set of case-seed pairs",
                                   coverage="SD uses ddof=0 over 200 draws. Count all 22500 cells with inclusive bounds."),
                  groups=groups, by_seed=seeds, per_case=cases, pairs=pairs, fits=rows,
                  observation_order="nk_observations.csv", block_a_comparison="nk_block_a_check.csv")
    write_json("nk_sensitivity_summary.json", result)
    print(json.dumps(checks, indent=2))
    print("Group, rho, N_K, ln K reduction (%), head reduction (%), head MSE skill")
    for r in groups:
        print(r["scenario"], r["rho"], r["n_k_obs"],
              *(f"{r[k]:.8f} +/- {r[k+'_seed_sd']:.8f}" for k in IMPROVEMENTS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Reuse local completed fits and finish the design.")
    mode.add_argument("--summarize", action="store_true", help="Check all saved fits and regenerate the outputs.")
    args = parser.parse_args()
    if not args.summarize:
        run_fits(args.resume)
    summarize()


if __name__ == "__main__":
    main()
