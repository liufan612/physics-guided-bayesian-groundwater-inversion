"""Train VI-DGP, tune PICD and fit the two benchmark layouts. Outputs go to runs/."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from datetime import datetime

sys.dont_write_bytecode = True
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
AC = ROOT / "R3/exp_ac"
RELEASE = ROOT / "WR_rebuild"
SOURCE = RELEASE / "outputs/mf6_highcontrast_physics_surrogate"
MF6 = Path(os.environ.get("MF6_EXE") or shutil.which("mf6") or "mf6").resolve()
OUT = HERE / "runs"
OUT.mkdir(exist_ok=True)
CACHE = OUT / ".cache"
CACHE.mkdir(exist_ok=True)
for name in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "CUDA_CACHE_PATH", "TORCH_HOME",
             "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "NUMBA_CACHE_DIR"):
    os.environ[name] = str(CACHE)
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "2"
sys.path.insert(0, str(RELEASE / "scripts"))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pyro
import pyro.distributions as dist
from pyro.infer import Trace_ELBO
from pyro.infer.autoguide import AutoDiagonalNormal
from pyro.infer.autoguide.initialization import init_to_feasible
import run_mf6_pilot_experiments as pilot

SCENARIOS = ("smooth", "mixed", "stripe")
REPS = (50, 105, 160)
IDS = tuple(b + j for b in REPS for j in range(5))
TRAIN = tuple(i for i in range(165) if i not in IDS)
VAL = tuple(b-j for b in REPS for j in range(5, 0, -1))
PILOT = 104  # mixed training case, excluded from pilot VAE and all final scores
COMMON, FIG = "common_idw", "figure8_learned"
LAYOUTS = {COMMON: IDS, FIG: REPS}
DEVICE = torch.device("cuda:0")
RANK, DRAWS = 64, 200
SEED = 20261215
CFG = pilot.make_config("journal_highcontrast_train")
CFG.kl_rank, CFG.kl_length_scale, CFG.residual_scale = 64, 12., .18
CFG.head_noise, CFG.logk_noise = .30, .20


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path):
    return Path(path).read_text(encoding="utf-8-sig")


def meta(path):
    return json.loads(read_json(path))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def npz(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def gpu(a):
    return torch.as_tensor(a, device=DEVICE)


def cpu(a):
    return a.detach().cpu().numpy()


def timer():
    torch.cuda.synchronize()
    return time.perf_counter()


def check_data():
    if not __debug__:
        raise RuntimeError("Use Python without -O so all checks are active")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for model fitting.")
    data = npz(SOURCE / "data/mf6_pilot_dataset.npz")
    assert tuple(data["case_id"]) == tuple(range(165))
    assert tuple(np.flatnonzero(data["split"] == "train")) == TRAIN
    assert tuple(np.flatnonzero(data["split"] == "eval")) == IDS
    assert tuple(data["scenario"]) == tuple(s for s in SCENARIOS for _ in range(55))
    assert data["head"].shape == data["logk"].shape == (165, 150, 150)
    np.testing.assert_array_equal(data["x"][:, 0], data["logk"])
    assert data["x"].shape == (165, 6, 150, 150)
    return data


def score(truth, pred):
    a, b = np.asarray(truth, np.float64), np.asarray(pred, np.float64)
    assert a.shape == b.shape and np.isfinite(b).all()
    mse = ((a-b)**2).mean()
    return float(np.sqrt(mse)), float(1 - mse / a.var())


class ConvVAE(nn.Module):
    """8 x 8 spatial bottleneck. One orthogonal coordinate models the field level.
    A fixed change of coordinates isolates the DC component. No input skips the latent.
    """
    def __init__(self):
        super().__init__()
        v = torch.full((64,), -1/8)
        v[0] += 1
        self.register_buffer("rot", torch.eye(64) - 2 * v.outer(v) / v.dot(v))
        self.enc = nn.Sequential(nn.Conv2d(1, 16, 5, padding=2), nn.SiLU(),
                                 nn.Conv2d(16, 24, 4, stride=2, padding=1), nn.SiLU(),
                                 nn.Conv2d(24, 32, 4, stride=2, padding=1), nn.SiLU(),
                                 nn.Conv2d(32, 2, 3, padding=1))
        self.enc_level = nn.Linear(1, 2)
        self.dec_level = nn.Linear(1, 1)
        with torch.no_grad():
            self.enc_level.weight.copy_(torch.tensor([[2.5], [0.]]))
            self.enc_level.bias.zero_()
            self.dec_level.weight.fill_(.4)
            self.dec_level.bias.zero_()
        self.dec = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.SiLU(),
                                 nn.ConvTranspose2d(32, 24, 4, stride=2, padding=1), nn.SiLU(),
                                 nn.ConvTranspose2d(24, 16, 4, stride=2, padding=1), nn.SiLU(),
                                 nn.Conv2d(16, 1, 5, padding=2))

    def encode(self, x):
        level = x.mean((2, 3))
        local = F.interpolate(x - level[:, :, None, None], size=32, mode="area")
        m, lv = self.enc(local).flatten(2).unbind(1)
        dc = self.enc_level(level)
        mu = torch.cat([dc[:, :1], (m @ self.rot)[:, 1:]], 1)
        logvar = torch.cat([dc[:, 1:] - 4., lv[:, 1:] - 2.], 1).clamp(-12., 3.)
        return mu, logvar

    def decode(self, z):
        z = z.reshape(-1, RANK)
        spatial = (z[:, 1:] @ self.rot[1:]).view(-1, 1, 8, 8)
        local = F.interpolate(self.dec(spatial), size=150, mode="bicubic", align_corners=False)
        return local - local.mean((2, 3), keepdim=True) + self.dec_level(z[:, :1])[:, :, None, None]

    def forward(self, x):
        mu, lv = self.encode(x)
        rec = self.decode(mu + torch.randn_like(mu) * (.5 * lv).exp())
        return F.mse_loss(rec, x), .5 * (mu.square() + lv.exp() - 1. - lv).mean()


def fit_vae(data, ids, beta, epochs, label, augment=False):
    assert set(ids) <= set(TRAIN) and len(ids) == len(set(ids))
    pyro.set_rng_seed(SEED)
    a = data["logk"][list(ids)]
    mean, std = float(a.mean(dtype="d")), float(a.std(dtype="d"))
    x = (gpu(a)[:, None] - mean) / std
    if augment:
        rng = np.random.default_rng(SEED)
        padded = F.pad(x, (10, 10, 10, 10), mode="reflect")
    net = ConvVAE().to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=.002, fused=True)
    trace = []
    start = timer()
    for epoch in range(1, epochs+1):
        weight = beta * min(1., .1 + epoch / (.25 * epochs))
        rate = .00015 + .00185 * (.5 + .5 * math.cos(math.pi*(epoch-1)/epochs))
        opt.param_groups[0]["lr"] = rate
        sums = torch.zeros(2, device=DEVICE)
        for ids_ in torch.randperm(len(x), device=DEVICE).split(15):
            if augment:
                i, j, orient = rng.integers([21, 21, 8])
                batch = padded.index_select(0, ids_)[:, :, i:i+150, j:j+150]
                if orient >= 4:
                    batch = batch.flip(2)
                batch = batch.rot90(int(orient % 4), (2, 3)).contiguous()
            else:
                batch = x.index_select(0, ids_)
            mse, kl = net(batch)
            loss = mse + weight * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums.add_(torch.stack((mse, kl)).detach(), alpha=len(ids_)/len(x))
        error, div = cpu(sums)
        trace.append(dict(epoch=epoch, lr=rate, beta=weight, mse=float(error), kl_per_dim=float(div)))
        if epoch % 50 == 0 or epoch == 1:
            print(label, epoch, "normalized mse, KL/dim", error, div, flush=True)
    elapsed = timer() - start
    write_csv(label + "_epochs.csv", trace)
    cfg = dict(seed=SEED, beta=beta, epochs=epochs, train_ids=list(ids), mean=mean, std=std, augment=augment,
               seconds=elapsed, label=label, device=torch.cuda.get_device_name(), batch=15)
    torch.save(dict(model=net.state_dict(), config=cfg), label + ".pt")
    return net.eval().requires_grad_(False), cfg


def load_vae(label="convvae"):
    saved = torch.load(label + ".pt", map_location=DEVICE, weights_only=True)
    net = ConvVAE().to(DEVICE)
    net.load_state_dict(saved["model"])
    return net.eval().requires_grad_(False), saved["config"]


@torch.no_grad()
def reconstruction(data, ids, net, cfg):
    x = gpu(data["logk"][list(ids)])[:, None]
    m, lv = net.encode((x-cfg["mean"])/cfg["std"])
    rec = net.decode(m) * cfg["std"] + cfg["mean"]
    errors = cpu((rec-x).double().square().mean((1, 2, 3)).sqrt())
    return dict(rmse=float(np.mean(errors)), cell_rmse=float(np.sqrt(np.mean(errors**2))),
                latent_second_moment=float((m.square()+lv.exp()).mean()),
                active_dims=int((m.var(0) > .01).sum()),
                kl_per_dim=float(.5*(m.square()+lv.exp()-1-lv).mean()),
                cases={str(i): float(e) for i, e in zip(ids, errors)})


def tune_vae(data, reuse_plain=False):
    sub = [i for i in TRAIN if i not in VAL]
    rows = []
    for augment, beta in [(a, b) for a in (False, True) for b in (.010, .035, .080)]:
        label = f"pilot_vae_{int(beta*1000):03d}" + ("_aug" if augment else "")
        if reuse_plain and not augment:
            net, cfg = load_vae(label)
            cfg["augment"] = False
        else:
            net, cfg = fit_vae(data, sub, beta, 200, label, augment)
        tr = reconstruction(data, sub, net, cfg)
        val = reconstruction(data, VAL, net, cfg)
        rows.append(dict(config=cfg, train=tr, validation=val))
        print("validation", beta, val["rmse"], tr["latent_second_moment"], val["active_dims"])
    # Prefer stronger regularization within 0.5% of the minimum validation error.
    best = min(r["validation"]["rmse"] for r in rows)
    selected = max((r for r in rows if r["validation"]["rmse"] <= 1.005 * best),
                   key=lambda r: r["config"]["beta"])
    write_json("vae_tuning.json", dict(pilots=rows, selected=selected["config"]))
    print("chosen beta", selected["config"]["beta"])


def train_vae(data):
    chosen = meta("vae_tuning.json")["selected"]
    net, cfg = fit_vae(data, TRAIN, chosen["beta"], 300, "convvae", chosen["augment"])
    write_json("vae_fit.json", dict(config=cfg, train=reconstruction(data, TRAIN, net, cfg)))
    print("VAE trained", cfg["seconds"], "s", flush=True)


def basis(layout):
    seed = 20260926 if layout == COMMON else 20260625
    filename = f"basis_{seed}_lc12.npz"
    v = npz(AC / "block_c_inputs" / layout / filename)
    assert int(v["seed"]) == seed and int(v["length"]) == 12
    if layout == COMMON:
        a = npz(AC / "block_a_inputs" / filename)
        for key in ("basis", "eigenvalues"):
            np.testing.assert_array_equal(v[key], a[key])
    b, lam = gpu(v["basis"]).flatten(1), gpu(v["eigenvalues"])
    assert b.shape == (64, 22500) and bool((lam > 0).all())
    return b, .18 * lam.clamp_min(1e-8).sqrt() / (lam.sum()+1e-8).sqrt()


def inputs(data, layout, cid):
    """Only the actual observations, the known stresses/BCs and the IDW map enter the fits."""
    if cid == PILOT:
        rng = np.random.default_rng(SEED + cid)
        kp, hp = pilot.choose_obs(CFG, rng, 231), pilot.choose_obs(CFG, rng, 300)
    else:
        assert cid in LAYOUTS[layout]
        name = f"input_{cid:04d}.npz"
        c = npz(AC / "block_c_inputs" / layout / name)
        if layout == COMMON:
            a = npz(AC / "block_a_inputs" / name)
            for key in ("k_points", "head_points", "k_values", "head_values", "idw", "x_other"):
                np.testing.assert_array_equal(a[key], c[key])
            rng = np.random.default_rng(20260926 + 1009*IDS.index(cid))
            kp, hp = pilot.choose_obs(CFG, rng, 231), pilot.choose_obs(CFG, rng, 900)
        else:
            rng = np.random.default_rng(20260625+919)
            for i in IDS:
                kp, hp = pilot.choose_obs(CFG, rng, 231), pilot.choose_obs(CFG, rng, 300)
                if i == cid:
                    break
        np.testing.assert_array_equal(c["k_points"], kp)
        np.testing.assert_array_equal(c["head_points"], hp)
        np.testing.assert_array_equal(c["true"], data["logk"][cid])
        np.testing.assert_array_equal(c["head_true"], data["head"][cid])
        np.testing.assert_array_equal(c["x_other"], data["x"][cid, 1:])
        hp = hp[:300]
    kv, hv = data["logk"][cid][tuple(kp.T)], data["head"][cid][tuple(hp.T)]
    idw = pilot.idw_interpolate(kp, kv, CFG)
    if cid != PILOT:
        np.testing.assert_array_equal(kv, c["k_values"])
        np.testing.assert_array_equal(hv, c["head_values"][:300])
        np.testing.assert_array_equal(idw, c["idw"])
    assert kp.shape == (231, 2) and hp.shape == (300, 2)
    return dict(k_points=kp, head_points=hp, k_values=kv, head_values=hv,
                idw=idw, other=data["x"][cid, 1:])


def obs_tensors(ins):
    def index(pts):
        return gpu(150 * pts[:, 0] + pts[:, 1])
    return index(ins["k_points"]), index(ins["head_points"]), gpu(ins["k_values"]), gpu(ins["head_values"])


def fit_path(method, layout, cid):
    dest = OUT / "fields" / layout
    dest.mkdir(parents=True, exist_ok=True)
    return dest / f"{method}_{cid:04d}.npz"


def fit_seed(layout, cid, method):
    return 20260927 + 37*cid + 300 + (500000 if method == "vidgp" else 600000) + 400000*(layout == FIG)


def surrogate():
    frozen = torch.load(SOURCE / "checkpoints/mf6_pilot_unet.pt", map_location=DEVICE, weights_only=True)
    net = pilot.UNetSmall(base=CFG.base_channels).to(DEVICE)
    net.load_state_dict(frozen["model"], strict=True)
    stats = frozen["stats"]
    prior = meta(HERE / "checkpoint_audit.json")["checkpoint_stats"]
    for key, value in prior.items():
        np.testing.assert_array_equal(stats[key], value)
    return net.eval().requires_grad_(False), stats


class DeepPrior:
    def __init__(self, vae, cfg, forward, stats, ins, head_noise=.30):
        self.head_noise = head_noise
        self.vae, self.cfg, self.net = vae, cfg, forward
        assert not any(p.requires_grad for m in (vae, forward) for p in m.parameters())
        self.xm = gpu(stats["x_mean"])[:, None, None]
        self.xs = gpu(stats["x_std"])[:, None, None]
        self.hm, self.hs = stats["head_mean"], stats["head_std"]
        self.other = (gpu(ins["other"]) - self.xm[1:]) / self.xs[1:]
        self.ki, self.hi, self.kv, self.hv = obs_tensors(ins)
        self.prior = dist.Normal(torch.zeros(64, device=DEVICE), torch.ones(64, device=DEVICE)).to_event(1)

    def fields(self, z):
        k = self.vae.decode(z) * self.cfg["std"] + self.cfg["mean"]
        x = torch.cat(((k - self.xm[0])/self.xs[0], self.other.expand(len(k), -1, -1, -1)), 1)
        h = self.net(x) * self.hs + self.hm
        return k.flatten(1), h.flatten(1)

    def model(self):
        z = pyro.sample("z", self.prior)
        k, h = self.fields(z)
        pyro.sample("obs_k", dist.Normal(k[0].index_select(0, self.ki), .20).to_event(1), obs=self.kv)
        pyro.sample("obs_h", dist.Normal(h[0].index_select(0, self.hi), self.head_noise).to_event(1), obs=self.hv)

    @torch.no_grad()
    def summarize(self, z):
        pairs = [self.fields(chunk) for chunk in z.split(20)]
        k, h = (torch.cat(parts, 0) for parts in zip(*pairs))
        low, high = torch.quantile(k, gpu([.025, .975]), dim=0)
        vals = dict(logk_mean=k.mean(0), logk_sd=k.std(0, correction=0), q025=low,
                    q975=high, head_mean=h.mean(0), head_sd=h.std(0, correction=0))
        return {key: t.view(150, 150) for key, t in vals.items()}

    def optimize(self, seed, lr, steps=750):
        pyro.clear_param_store()
        pyro.set_rng_seed(seed)
        guide = AutoDiagonalNormal(self.model, init_loc_fn=init_to_feasible, init_scale=.12)
        guide()
        elbo = Trace_ELBO(num_particles=1)
        opt = torch.optim.Adam(guide.parameters(), lr=lr, fused=True)
        losses = []
        start = timer()
        with pyro.validation_enabled(False):
            for i in range(steps):
                opt.param_groups[0]["lr"] = lr*(.1+.9*min(1., (steps-i)/(.4*steps)))
                opt.zero_grad(set_to_none=True)
                loss = elbo.differentiable_loss(self.model, guide)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
        with torch.no_grad():
            z = guide.get_posterior().sample((DRAWS,))
            values = self.summarize(z)
            values.update(neg_elbo=torch.stack(losses), loc=guide.loc, scale=guide.scale, z=z)
        secs = timer()-start
        result = {k: cpu(v) for k, v in values.items()}
        assert result["z"].shape == (200, 64) and np.all(result["scale"] > 0)
        assert all(np.isfinite(v).all() for v in result.values())
        return dict(**result, seconds=secs, fit_seed=seed, lr=lr)


def vi_diagnostics(values):
    losses = values["neg_elbo"].astype(float)
    return dict(first50=float(losses[:50].mean()), previous50=float(losses[-100:-50].mean()),
                final50=float(losses[-50:].mean()), final50_sd=float(losses[-50:].std()),
                mean_latent_sd=float(values["scale"].mean()))


def tune_vi(data):
    cfg = meta("vae_tuning.json")["selected"]
    assert PILOT not in cfg["train_ids"]
    ins = inputs(data, COMMON, PILOT)
    target = DeepPrior(*load_vae(cfg["label"]), *surrogate(), ins)
    target.optimize(SEED, .035, 4)
    results = []
    for rate in (.025, .055, .10):
        v = target.optimize(SEED, rate)
        np.savez(f"vi_pilot_lr{int(1000*rate):03d}.npz", **v)
        r = dict(lr=rate, **vi_diagnostics(v), seconds=v["seconds"],
                 k_rmse=score(data["logk"][PILOT], v["logk_mean"])[0],
                 head_rmse=score(data["head"][PILOT], v["head_mean"])[0])
        print("VI pilot", r, flush=True)
        results.append(r)
    choice = min(results, key=lambda r: r["final50"])
    write_json("vi_tuning.json", dict(case_id=PILOT, pilots=results, selected_lr=choice["lr"],
                                      vae_label=cfg["label"], steps=750, seed=SEED))


def fit_vi(data, resume=False):
    lr = meta("vi_tuning.json")["selected_lr"]
    vae, cfg = load_vae()
    assert tuple(cfg["train_ids"]) == TRAIN
    net, stats = surrogate()
    warm = DeepPrior(vae, cfg, net, stats, inputs(data, COMMON, PILOT))
    warm.optimize(SEED, lr, 5)
    for layout, cases in LAYOUTS.items():
        for cid in cases:
            path = fit_path("vidgp", layout, cid)
            ins = inputs(data, layout, cid)
            if resume and path.exists():
                old = npz(path)
                assert float(old["lr"]) == lr and float(old["vae_seconds"]) == cfg["seconds"]
                continue
            target = DeepPrior(vae, cfg, net, stats, ins)
            v = target.optimize(fit_seed(layout, cid, "vidgp"), lr)
            np.savez(path, case_id=cid, layout=layout, **v, vae_seconds=cfg["seconds"])
            print("VI-DGP", layout, cid, v["seconds"], vi_diagnostics(v), flush=True)


def stresses(data):
    """Recover separate recharge and WEL fluxes with the exact generator RNG.
    The pilot stores only their sum per area. Verify every input before using them.
    """
    rng = np.random.default_rng(CFG.seed)
    result = {}
    for cid, scenario in enumerate(data["scenario"]):
        k = pilot.sample_logk(scenario, CFG, rng).astype("f")
        left = pilot.make_left_boundary(CFG, rng).astype("f")
        rch, wel, q = pilot.sample_source_sink_field(CFG, rng)
        np.testing.assert_array_equal(pilot.build_input(k, left, q, CFG), data["x"][cid])
        result[cid] = left, rch, wel
    return result


def run_mf6(k, stress, label):
    if not MF6.is_file():
        raise FileNotFoundError("Set MF6_EXE to the MODFLOW 6 executable or place mf6 on PATH.")
    # The original wrapper clears an existing workspace. Give each call a fresh child.
    ws = OUT / "mf6_runs" / (label + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    assert not ws.exists() and OUT in ws.resolve().parents
    t = time.perf_counter()
    h = pilot.run_mf6_case(k, *stress, CFG, MF6, ws)
    elapsed = time.perf_counter()-t
    assert b"normal termination" in (ws / "mfsim.lst").read_bytes().lower()
    assert np.isfinite(h).all() and np.max(np.abs(h)) < 1000
    return h, elapsed, str(ws.relative_to(OUT).as_posix())


def impose_bc(head, left, right):
    return torch.cat((left, head[:, 1:-1], right), 1)


class HeadDecoder(nn.Module):
    """Untrained conditional CNN. Its last layers are local conductivity-weighted
    convolutions with a known source bias, to attenuate grid-scale flow defects.
    There is no trained forward model, global PDE solve or reference head input.
    """
    def __init__(self, filters):
        super().__init__()
        self.filters = filters
        self.coarse = nn.Sequential(nn.Conv2d(7, 24, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(24, 16, 3, padding=1), nn.SiLU())
        self.fine = nn.Sequential(nn.Conv2d(19, 24, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(24, 16, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(16, 1, 3, padding=1))
        self.register_buffer("xi", torch.randn(1, 4, 10, 10))
        self.register_buffer("x", torch.linspace(0, 1, 150)[None].expand(150, -1).clone())
        self.register_buffer("y", self.x.T.contiguous())

    def forward(self, k, other):
        q = other[0]
        left, right = other[1, :, :1], other[2, :, -1:]
        cond = torch.stack((k/2, self.x, self.y))[None]
        small = torch.cat([F.avg_pool2d(cond, 15), self.xi], 1)
        up = F.interpolate(self.coarse(small), size=30, mode="bilinear", align_corners=False)
        corr = self.fine(torch.cat([up, F.avg_pool2d(cond, 5)], 1))
        corr = F.interpolate(corr, size=150, mode="bicubic", align_corners=False)[0, 0]
        raw = left*(1-self.x) + right*self.x + corr
        h = impose_bc(raw, left, right).double()
        if self.filters:
            t = k.double().clamp(-8., 8.).exp()*100.
            e = 2*t[:, :-1]*t[:, 1:]/(t[:, :-1]+t[:, 1:]+1e-8)
            s = 2*t[:-1]*t[1:]/(t[:-1]+t[1:]+1e-8)
            g = torch.stack((F.pad(e, (0, 1)), F.pad(e, (1, 0)),
                             F.pad(s, (0, 0, 0, 1)), F.pad(s, (0, 0, 1, 0))))
            diag = g.sum(0)
            mask = torch.ones_like(diag)
            mask[:, 0] = mask[:, -1] = 0.
            weights = g * (.5*mask / diag)
            bias = (.5*mask / diag) * q.double() * (CFG.delr*CFG.delc)
            center = 1. - .5*mask
            # Short stacks of damped local relaxation with a momentum skip.
            for depth in self.filters:
                prev = h
                for j in range(depth):
                    v = h + (j/(j+3.))*(h-prev)
                    a = F.pad(v, (1, 1, 1, 1))
                    neigh = torch.stack((a[1:-1, 2:], a[1:-1, :-2], a[2:, 1:-1], a[:-2, 1:-1]))
                    prev, h = h, center*v + (weights*neigh).sum(0) + bias
        return impose_bc(h, left.double(), right.double())


def residual(k, h, q):
    # Identity stats pass physical variables and the exact q directly to the released loss.
    stats = dict(head_mean=0., head_std=1., x_mean=[0., 0.], x_std=[1., 1.])
    if torch.cuda.is_current_stream_capturing():
        stats.update(x_mean=torch.zeros(2, device=k.device, dtype=h.dtype),
                     x_std=torch.ones(2, device=k.device, dtype=h.dtype))
    return pilot.pde_residual_loss(h[None, None], torch.stack((k, q))[None].to(h.dtype), stats, CFG)


def k_field(z, mu, b, scale):
    return (mu.flatten() + (z * scale) @ b).view(150, 150)


class CoupledFit:
    def __init__(self, ins, kl, filters):
        import warnings
        self.filters = filters
        self.net = HeadDecoder(filters).to(DEVICE)
        self.z = nn.Parameter(torch.zeros(64, device=DEVICE))
        self.b, self.scale = (t.clone() for t in kl)
        self.mu, self.other = gpu(ins["idw"]).clone(), gpu(ins["other"]).clone()
        self.obs = obs_tensors(ins)
        self.z_lr, self.h_lr, self.lam = [gpu(x) for x in (0., .003, 1000.)]
        self.opt = torch.optim.Adam([dict(params=self.net.parameters(), lr=self.h_lr),
                                     dict(params=[self.z], lr=self.z_lr)], fused=True, capturable=True)
        # Static buffers, freshly reset weights and Adam moments for each case.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        self.graph = torch.cuda.CUDAGraph()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="To copy construct from a tensor.*")
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.step()
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(self.graph, stream=stream):
                self.terms = self.step()

    def objective(self):
        ki, hi, kv, hv = self.obs
        k = k_field(self.z, self.mu, self.b, self.scale)
        h = self.net(k, self.other)
        kmis = .5 * ((k.flatten()[ki] - kv) / .2).square().sum()
        hmis = .5 * ((h.flatten()[hi] - hv) / .3).square().sum()
        penalty = .5 * self.z.square().sum()
        pde = residual(k, h, self.other[0])
        total = kmis + hmis + penalty + self.lam * pde
        return torch.stack((total, kmis, hmis, penalty, pde)), k, h

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        terms, _, _ = self.objective()
        terms[0].backward()
        self.opt.step()
        return terms.detach()

    @torch.no_grad()
    def optimize(self, ins, kl, seed, weight, warm=200, joint=1300):
        pyro.set_rng_seed(seed)
        self.net.load_state_dict(HeadDecoder(self.filters).state_dict())
        self.z.zero_()
        self.mu.copy_(gpu(ins["idw"]))
        self.other.copy_(gpu(ins["other"]))
        for dst, src in zip((*self.obs, self.b, self.scale), (*obs_tensors(ins), *kl)):
            dst.copy_(src)
        for state in self.opt.state.values():
            for value in state.values():
                value.zero_()
        trace = torch.empty((warm+joint, 5), dtype=torch.float64, device=DEVICE)
        self.lam.fill_(weight)
        self.z_lr.zero_()
        self.h_lr.fill_(.004)
        start = timer()
        for step in range(warm + joint):
            if step == warm:
                assert torch.equal(self.z, torch.zeros_like(self.z))
                for value in self.opt.state[self.z].values():
                    value.zero_()
            if step >= warm and (step-warm) % 10 == 0:
                progress = (step-warm)/joint
                decay = .002 + .998 * .5*(1 + math.cos(math.pi*progress))
                self.h_lr.fill_(.003 * decay)
                self.z_lr.fill_(.035 * decay)
            self.graph.replay()
            trace[step].copy_(self.terms)
        terms, k, h = self.objective()
        elapsed = timer()-start
        tv = cpu(trace)
        assert np.all(np.isfinite(tv)) and np.isfinite(cpu(terms)).all()
        np.testing.assert_array_equal(cpu(h)[:, 0], ins["other"][1, :, 0])
        np.testing.assert_array_equal(cpu(h)[:, -1], ins["other"][2, :, -1])
        assert np.linalg.norm(cpu(self.z)) > 1e-5
        return dict(z=cpu(self.z), logk_mean=cpu(k), head_mean=cpu(h), losses=tv, terms=cpu(terms),
                    fit_seed=seed, seconds=elapsed, pde_weight=weight, warm=warm, joint=joint,
                    filters=np.asarray(self.filters, dtype=np.int64))


def picd_stats(data, cid, v):
    p0, pw, pf = (float(x[-1]) for x in (v["losses"][0], v["losses"][int(v["warm"])], v["terms"]))
    return dict(k_rmse=score(data["logk"][cid], v["logk_mean"])[0],
                decoded_rmse=score(data["head"][cid], v["head_mean"])[0],
                mf6_rmse=score(data["head"][cid], v["mf6_head"])[0],
                decoder_to_mf6=score(v["mf6_head"], v["head_mean"])[0],
                pde_initial=p0, pde_warm=pw, pde_final=pf, pde_drop=p0/pf,
                z_norm=float(np.linalg.norm(v["z"])), objective=float(v["terms"][0]),
                seconds=float(v["seconds"]), mf6_seconds=float(v["mf6_seconds"]))


def solve_picd(fit, ins, kl, stress, seed, weight, path, **kwargs):
    v = fit.optimize(ins, kl, seed, weight, **kwargs)
    h, elapsed, ws = run_mf6(v["logk_mean"], stress, path.stem)
    v.update(mf6_head=h, mf6_seconds=elapsed, workspace=ws)
    np.savez(path, **v)
    torch.save(fit.net.state_dict(), path.with_suffix(".pt"))
    return v


def picd_trials(data, filters, weights, reuse):
    ins = inputs(data, COMMON, PILOT)
    kl = basis(COMMON)
    stress = stresses(data)[PILOT]
    fit = None if reuse else CoupledFit(ins, kl, filters)
    rows = []
    for weight in weights:
        path = OUT / ("pilot_picd_" + "_".join(map(str, filters)) + f"_w{int(weight)}.npz")
        v = npz(path) if reuse else solve_picd(fit, ins, kl, stress, SEED, weight, path)
        row = dict(case_id=PILOT, filters=filters, weight=weight, fields=path.name,
                   **picd_stats(data, PILOT, v))
        print("PICD pilot", row, flush=True)
        rows.append(row)
    return rows


def tune_picd(data, reuse=False):
    rows = []
    for filters, weights in [((16,)*3, (1e4, 1e5, 1e6)), ((), (1e5,)), ((24,)*3, (1e5, 3e5))]:
        rows.extend(picd_trials(data, filters, weights, reuse))
    viable = [r for r in rows if r["pde_drop"] >= 100 and r["decoder_to_mf6"] <= .03]
    best = min(viable, key=lambda r: r["mf6_rmse"])
    write_json("picd_tuning.json", dict(pilots=rows, selected=best, seed=SEED, warm=200, joint=1300))


def fit_picd(data, resume=False):
    best = meta("picd_tuning.json")["selected"]
    stress = stresses(data)
    fit = CoupledFit(inputs(data, COMMON, PILOT), basis(COMMON), best["filters"])
    for layout, ids in LAYOUTS.items():
        kl = basis(layout)
        for cid in ids:
            path = fit_path("picd", layout, cid)
            ins = inputs(data, layout, cid)
            if resume and path.exists() and path.with_suffix(".pt").exists():
                v = npz(path)
                assert float(v["pde_weight"]) == best["weight"] and list(v["filters"]) == best["filters"]
                assert int(v["fit_seed"]) == fit_seed(layout, cid, "picd")
                continue
            v = solve_picd(fit, ins, kl, stress[cid], fit_seed(layout, cid, "picd"), best["weight"], path)
            print("PICD", layout, cid, picd_stats(data, cid, v), flush=True)


def physical_vi(data):
    stress = stresses(data)
    for layout, cases in LAYOUTS.items():
        for cid in cases:
            src = fit_path("vidgp", layout, cid)
            row = npz(src)
            head, elapsed, folder = run_mf6(row["logk_mean"], stress[cid], src.stem)
            row.update(mf6_head=head, mf6_seconds=elapsed, workspace=folder)
            np.savez(src, **row)


def main():
    stages = {"tune-vae": tune_vae, "train-vae": train_vae, "tune-vi": tune_vi,
              "vi": fit_vi, "physical-vi": physical_vi, "tune-picd": tune_picd, "picd": fit_picd}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all",) + tuple(stages), default="all")
    args = parser.parse_args()
    os.chdir(OUT)
    data = check_data()
    for stage in stages if args.stage == "all" else (args.stage,):
        print(stamp(), stage, flush=True)
        stages[stage](data)


if __name__ == "__main__":
    main()
