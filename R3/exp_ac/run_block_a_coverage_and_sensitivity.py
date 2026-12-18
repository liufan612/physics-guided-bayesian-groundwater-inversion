"""R3 A1–A3. Requires PyTorch with CUDA.
Run without options to reproduce all fits. --resume uses existing individual fit files.
All paths are relative to this script. Released project assets are read-only.
"""
from __future__ import annotations

import csv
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
CACHE = OUT / ".cache"
CACHE.mkdir(exist_ok=True)
for var in ("MPLCONFIGDIR", "CUDA_CACHE_PATH", "TORCH_HOME", "TEMP", "TMP", "TMPDIR"):
    os.environ[var] = str(CACHE)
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
METRICS = ("k_rmse", "k_r2", "k_sd", "width95", "coverage95", "qwidth95",
           "qcoverage95", "head_rmse", "head_r2", "seconds")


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
                n_k_obs=231, rank=RANK, n_inducing=cfg.kl_n_inducing, common_design_seed=OBS_SEED,
                scale="rho * sqrt(eigenvalue) / sqrt(sum(eigenvalues))",
                common_layout="default_rng(20260926 + 1009 * case_position), 231 K then 900 nested heads",
                svi="AutoDiagonalNormal, one pathwise Trace ELBO particle, Adam lr=0.035, 500 updates, 200 draws",
                precision="float32 forward and fitting, float64 metric reductions",
                timing="CUDA synchronized wall seconds, warm, fit and posterior field propagation through mean/SD and K quantiles, excluding setup, scores and I/O")
    print(meta["gpu"], "training-only mean", train_mean, "frozen normalization", stats["logk_mean"], flush=True)
    return data, cfg, model, stats, original_stats, meta


def basis_for(cfg, length, folder):
    b, v, _ = pilot.build_kl_basis(cfg, RANK, length_scale=float(length))
    assert b.shape == (64, 150, 150) and torch.all(v > 0)
    path = folder / f"basis_{cfg.seed}_lc{length}.npz"
    save_npz(path, basis=b.numpy(), eigenvalues=v.numpy(), seed=cfg.seed, length=length)
    return b.to(DEVICE).flatten(1), v.to(DEVICE)


def case_input(data, cfg, cid, pos, folder, plan=None, learned=None):
    if plan is None:
        rng = np.random.default_rng(OBS_SEED + pos * 1009)
        kp = pilot.choose_obs(cfg, rng, 231)
        hp = pilot.choose_obs(cfg, rng, 900)
    else:
        kp, hp = plan[cid]
    k, h = data["logk"][cid], data["head"][cid]
    idw = pilot.idw_interpolate(kp, k[tuple(kp.T)], cfg)
    ins = dict(case_id=cid, scenario=str(data["scenario"][cid]), true=k, head_true=h,
               k_points=kp, head_points=hp, k_values=k[tuple(kp.T)], head_values=h[tuple(hp.T)],
               idw=idw, x_other=data["x"][cid, 1:])
    if learned is not None:
        ins["learned"] = learned
    save_npz(folder / f"input_{cid:04d}.npz", **ins)
    return ins


class Target:
    """Static device buffers let all fits of the same shape reuse one captured GPU step."""
    def __init__(self, model, stats, nh):
        self.model, self.nh = model, nh
        self.xm = cuda(np.array(stats["x_mean"], np.float32))[:, None, None]
        self.xs = cuda(np.array(stats["x_std"], np.float32))[:, None, None]
        self.hm, self.hs = stats["head_mean"], stats["head_std"]
        self.other = torch.zeros((5, 150, 150), device=DEVICE)
        self.mu = torch.zeros(22500, device=DEVICE)
        self.basis = torch.zeros((64, 22500), device=DEVICE)
        self.scale = torch.ones(64, device=DEVICE)
        self.ki = torch.zeros(231, dtype=torch.long, device=DEVICE)
        self.hi = torch.zeros(nh, dtype=torch.long, device=DEVICE)
        self.y = torch.zeros(231 + nh, device=DEVICE)
        self.sigma = torch.ones_like(self.y)
        self.k_basis = torch.zeros((64, 231), device=DEVICE)
        self.k_mu = torch.zeros(231, device=DEVICE)

    @torch.no_grad()
    def set_data(self, ins, mu, basis, rho=.18, alpha=1.):
        b, v = basis
        self.basis.copy_(b)
        self.scale.copy_(rho * v.clamp_min(1e-8).sqrt() / (v.sum() + 1e-8).sqrt())
        self.mu.copy_(cuda(mu).flatten())
        self.other.copy_((cuda(ins["x_other"]) - self.xm[1:]) / self.xs[1:])
        for idx, pts in [(self.ki, ins["k_points"]), (self.hi, ins["head_points"][:self.nh])]:
            idx.copy_(cuda(pts[:, 0] * 150 + pts[:, 1]))
        self.k_basis.copy_(self.basis[:, self.ki])
        self.k_mu.copy_(self.mu[self.ki])
        self.y[:231].copy_(cuda(ins["k_values"]))
        self.y[231:].copy_(cuda(ins["head_values"][:self.nh]))
        self.sigma[:231].fill_(.20 * alpha)
        self.sigma[231:].fill_(.30 * alpha)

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
    return dict(k_rmse=kr, k_r2=k2, k_sd=float(sd.mean()), width95=float(3.92 * sd.mean()),
                coverage95=hits / k.size, hits95=hits, qwidth95=float((hi - lo).mean()),
                qcoverage95=qhits / k.size, qhits95=qhits, cells=k.size, head_rmse=hr, head_r2=h2)


def avg(x):
    return float(np.mean(x, dtype=np.float64))


def sd(x):
    return float(np.std(x, dtype=np.float64, ddof=1)) if len(x) > 1 else None


import argparse

A_DIR = OUT / "block_a_fields"
A_INPUTS = OUT / "block_a_inputs"
# Distinct A3 settings. The shared centre is the exact A1 run on these three cases.
GRID = [
    ("baseline", .18, 12, 1.),
    ("rho050", .50, 12, 1.), ("rho100", 1., 12, 1.), ("rho150", 1.5, 12, 1.),
    ("lc06", .18, 6, 1.), ("lc24", .18, 24, 1.),
    ("rho100_lc06", 1., 6, 1.), ("rho100_lc24", 1., 24, 1.),
    ("alpha05", .18, 12, .5), ("alpha20", .18, 12, 2.)]
A_KEYS = ("block", "setting", "method", "prior", "rho", "lc", "alpha", "sigma_k",
          "sigma_h", "n_head_obs", "n_head_used")


def design(cid):
    for n in (0, 300, 900):
        for method in ("joint", "k_only"):
            yield "A1", "baseline", method, "idw", .18, 12, 1., n
    for rho in (.18, 1.):
        for n in (0, 300):
            yield "A2", "constant018" if rho == .18 else "constant100", "joint", "train_constant", rho, 12, 1., n
    if cid in REPS:
        for name, rho, lc, alpha in GRID[1:]:
            yield "A3", name, "joint", "idw", rho, lc, alpha, 300


def reference_check(fits, ins, basis):
    """Replay archived A1 with 40 draws and its original seed, outside the new estimates."""
    path = HERE / "legacy/common_prior_head_ablation.csv"
    with path.open(encoding="utf-8-sig") as f:
        old = [r for r in csv.DictReader(f) if r["case_id"] == "50" and r["method"] == "common_prior_head_k"]
    deltas = {}
    for n in (0, 300, 900):
        ref = next(r for r in old if int(r["n_head_obs"]) == n)
        fit = fits[n]
        fit.t.set_data(ins, ins["idw"], basis)
        v, _ = timed(fit.t, lambda: fit.run(OBS_SEED + 50 * 37 + n, draws=40))
        m = scores(ins, v)
        diffs = {key: abs(m[key] - float(ref[old_key])) for key, old_key in
                 [("k_rmse", "k_rmse"), ("head_rmse", "head_rmse"), ("k_sd", "posterior_std_mean")]}
        assert max(diffs.values()) < .001, diffs
        deltas[n] = diffs
    return deltas


def run_fits(resume=False):
    start = time.perf_counter()
    A_DIR.mkdir(exist_ok=True)
    A_INPUTS.mkdir(exist_ok=True)
    data, cfg, model, stats, _, meta = load_problem()
    bases = {lc: basis_for(cfg, lc, A_INPUTS) for lc in (12, 6, 24)}
    constant = np.full((150, 150), meta["train_mean"], np.float32)
    fits = {n: SVIFit(Target(model, stats, n)) for n in (0, 300, 900)}
    meta.update(seeds=SEEDS, steps=STEPS, draws=DRAWS, constant_float32=float(constant[0, 0]),
                fit_seed="seed + 37*case_id + n_head_obs + (100000 for the separate K-only branch)",
                coverage="all 22500 cells, inclusive mean +/- 1.96 population SD and linearly interpolated q025..q975",
                start=datetime.now().astimezone().isoformat())
    rows = []
    for pos, cid in enumerate(IDS):
        ins = case_input(data, cfg, cid, pos, A_INPUTS)
        if pos == 0:
            meta["archive_replay_abs_error_40draws_case50"] = reference_check(fits, ins, bases[12])
            print("40-draw reference", meta["archive_replay_abs_error_40draws_case50"], flush=True)
            write_json("block_a_protocol.json", meta)
        for block, name, method, prior, rho, lc, alpha, n in design(cid):
            used = n if method == "joint" else 0
            fit = fits[used]
            mu = ins["idw"] if prior == "idw" else constant
            fit.t.set_data(ins, mu, bases[lc], rho, alpha)
            for seed in SEEDS:
                actual = seed + cid * 37 + n + (100000 if method == "k_only" else 0)
                path = A_DIR / f"{block}_{cid:04d}_{name}_{method}_h{n}_{seed}.npz"
                if resume and path.exists():
                    with np.load(path) as f:
                        v = dict(f)
                    elapsed = float(v["seconds"])
                    assert int(v["fit_seed"]) == actual and v["z"].shape == (DRAWS, RANK)
                else:
                    v, elapsed = timed(fit.t, lambda: fit.run(actual))
                    save_npz(path, **v, case_id=cid, fit_seed=actual, n_head_used=used, prior=prior,
                             rho=rho, lc=lc, alpha=alpha, seconds=elapsed, steps=STEPS)
                rows.append(dict(block=block, setting=name, method=method, case_id=cid,
                                 scenario=ins["scenario"], seed=seed, fit_seed=actual, prior=prior, rho=rho,
                                 lc=lc, alpha=alpha, sigma_k=.2*alpha, sigma_h=.3*alpha,
                                 n_k_obs=231, n_head_obs=n, n_head_used=used, draws=DRAWS, steps=STEPS,
                                 **scores(ins, v), loss_initial=float(v["loss_initial"]),
                                 loss_final=float(v["loss_final"]), seconds=elapsed, fields=rel(path)))
            print(f"{len(rows):3d}/531  {cid:03d} {block} {name} {method} h={n}  "
                  f"K RMSE {avg([r['k_rmse'] for r in rows[-3:]]):.5f}   "
                  f"elapsed {time.perf_counter()-start:.1f}s", flush=True)
        save_csv("block_a_fits.csv", rows)
    assert len(rows) == 531
    meta.update(end=datetime.now().astimezone().isoformat(), fits=len(rows),
                fit_seconds=sum(r["seconds"] for r in rows),
                peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20)
    write_json("block_a_protocol.json", meta)
    return rows, meta



def read_fits(block):
    def parse(key, value):
        if key in ("case_id","seed","fit_seed","n_k_obs","n_head_obs","n_head_used","draws","members",
                   "steps","lc","hits95","qhits95","cells"):
            return int(value)
        if key in METRICS + ("rho","alpha","sigma_k","sigma_h","loss_initial","loss_final"):
            return float(value)
        return value
    with (OUT / f"block_{block}_fits.csv").open(encoding="utf-8-sig") as f:
        return [{k: parse(k, v) for k, v in r.items()} for r in csv.DictReader(f)]


def check_field(row, ins, mu, basis, rho):
    """Recompute all grid metrics. Replay the latent distribution at 151 spread-out cells."""
    with np.load(OUT / row["fields"]) as f:
        values = dict(f)
    assert int(values["fit_seed"]) == row["fit_seed"] and int(values["case_id"]) == row["case_id"]
    assert values["z"].shape == (row.get("draws", row.get("members")), 64)
    for k in ("logk_mean", "logk_sd", "q025", "q975", "head_mean", "head_sd"):
        assert values[k].shape == (150, 150) and np.isfinite(values[k]).all()
    for k, value in scores(ins, values).items():
        np.testing.assert_allclose(row[k], value, rtol=1e-12, atol=1e-12)
    assert abs(float(values["seconds"]) - row["seconds"]) < 1e-10 and row["seconds"] > 0
    jj = np.linspace(0, 22499, 151, dtype=int)
    b, v = basis
    scale = rho * np.sqrt(v) / np.sqrt(np.sum(v) + 1e-8)
    samples = mu.ravel()[jj] + (values["z"] * scale) @ b.reshape(64,-1)[:,jj]
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    for key, arr in [("logk_mean", samples.mean(0)), ("logk_sd", samples.std(0)), ("q025", lo), ("q975", hi)]:
        np.testing.assert_allclose(values[key].ravel()[jj], arr, atol=3e-5, rtol=2e-5)
    return values


def partitions(rows, keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    for key, group in groups.items():
        yield dict(zip(keys, key)), group


def subsets(rows):
    for s in (*SCENARIOS, "pooled"):
        yield s, (rows if s == "pooled" else [r for r in rows if r["scenario"] == s])


def fmt(val, places=5):
    return "—" if val is None else f"{val:.{places}f}"


def pm(r, key, spread="case_sd", places=5):
    factor = 100 if key in ("coverage95", "qcoverage95") else 1
    v = fmt(factor*r[key], places)
    s = r.get(key + "_" + spread)
    return v if s is None else v + " ± " + fmt(factor*s, places)


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(v) for v in cells) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers))] + [line(r) for r in rows]) + "\n"


def basis_np(path):
    with np.load(path) as f:
        return f["basis"], f["eigenvalues"]


def verify_a(rows, meta):
    assert len(rows) == 531 and len(set(r["fields"] for r in rows)) == 531
    bases = {lc: basis_np(A_INPUTS / f"basis_{OBS_SEED}_lc{lc}.npz") for lc in (6,12,24)}
    constant = np.full((150,150), meta["train_mean"], np.float32)
    assert not np.ptp(constant) and meta["training_cases"] == 150
    expected = {(cid, *spec, seed) for cid in IDS for spec in design(cid) for seed in SEEDS}
    actual = {(r["case_id"],r["block"],r["setting"],r["method"],r["prior"],r["rho"],r["lc"],
               r["alpha"],r["n_head_obs"],r["seed"]) for r in rows}
    assert actual == expected
    for ix, cid in enumerate(IDS):
        with np.load(A_INPUTS / f"input_{cid:04d}.npz") as f:
            ins = dict(f)
        rng = np.random.default_rng(OBS_SEED + 1009*ix)
        for key, n in (("k_points", 231), ("head_points", 900)):
            idx = rng.choice(148*148, n, replace=False)
            np.testing.assert_array_equal(ins[key], np.stack((idx//148+1, idx%148+1), axis=1))
        np.testing.assert_array_equal(ins["k_values"], ins["true"][tuple(ins["k_points"].T)])
        np.testing.assert_array_equal(ins["head_values"], ins["head_true"][tuple(ins["head_points"].T)])
        for r in (r for r in rows if r["case_id"] == cid):
            assert (r["steps"],r["draws"],r["n_k_obs"]) == (500,200,231)
            assert r["n_head_used"] == (r["n_head_obs"] if r["method"] == "joint" else 0)
            assert r["fit_seed"] == r["seed"] + 37*cid + r["n_head_obs"] + 100000*(r["method"]=="k_only")
            mu = constant if r["block"] == "A2" else ins["idw"]
            v = check_field(r, ins, mu, bases[r["lc"]], r["rho"])
            assert np.all(v["scale"] > 0) and v["loc"].shape == v["scale"].shape == (64,)
            assert np.isfinite([r["loss_initial"],r["loss_final"]]).all()
    return dict(unique_fits=531, A1=270, A2=180, A3_new=81, A3_shared=9, checked_grids=531,
                all_15_observation_layouts_reproduced=True, latent_cells_checked_per_fit=151,
                full_grid_intervals_checked=531*22500, latent_draws=531*200,
                reference_abs_errors=meta["archive_replay_abs_error_40draws_case50"])


def skill(h, h0):
    a, b = np.asarray(h, dtype=np.float64), np.asarray(h0, dtype=np.float64)
    return dict(head_mse_skill=float(1 - np.mean(a*a)/np.mean(b*b)),
                head_rmse_reduction_pct=float(100*(1-a.mean()/b.mean())))


def aggregate_a(fits):
    rows = [dict(r) for r in fits]
    # Count this centre once in each relevant table, never as additional independent fits.
    rows += [dict(r, block="A3") for r in fits if r["block"] == "A1" and r["case_id"] in REPS
             and r["n_head_obs"] == 300 and r["method"] == "joint"]
    zero = {(r["block"],r["setting"],r["method"],r["case_id"],r["seed"]):r["head_rmse"]
            for r in rows if r["n_head_obs"] == 0}
    extra = ("head_mse_skill", "head_rmse_reduction_pct")
    for r in rows:
        ref = zero.get((r["block"],r["setting"],r["method"],r["case_id"],r["seed"]))
        r["zero_head_rmse"] = ref
        r.update(skill([r["head_rmse"]],[ref]) if ref is not None else dict.fromkeys(extra))
    cases, seeds, groups = [], [], []
    for label, subset in partitions(rows, A_KEYS):
        keys = METRICS + extra if label["block"] != "A3" else METRICS
        bycase = []
        for case_id, cr in partitions(subset, ("case_id","scenario")):
            out = dict(**label, **case_id, n_seeds=len(cr))
            for k in METRICS + extra:
                vals = [r[k] for r in cr]
                out[k] = avg(vals) if k in keys else None
                out[k+"_seed_sd"] = sd(vals) if k in keys else None
            bycase.append(out)
        cases.extend(bycase)
        for scenario, part in subsets(subset):
            cs = [r for r in bycase if scenario=="pooled" or r["scenario"]==scenario]
            label2 = dict(**label, scenario=scenario, n_cases=len(cs))
            byseed = []
            for seed, sr in partitions(part, ("seed",)):
                assert len(sr) == len(cs)
                out = dict(**label2, **seed)
                for k in METRICS + extra:
                    vals = [r[k] for r in sr]
                    out[k] = avg(vals) if k in keys else None
                    out[k+"_case_sd"] = sd(vals) if k in keys else None
                if extra[0] in keys:
                    out.update(skill([r["head_rmse"] for r in sr],[r["zero_head_rmse"] for r in sr]))
                byseed.append(out)
            seeds.extend(byseed)
            assert len(byseed) == 3
            out = dict(**label2, n_seeds=len(byseed))
            for k in METRICS + extra:
                out[k] = avg([r[k] for r in byseed]) if k in keys else None
                out[k+"_seed_sd"] = sd([r[k] for r in byseed]) if k in keys else None
                out[k+"_case_sd"] = sd([r[k] for r in cs]) if k in keys else None
            # Ratios over all paired case-seed values and casewise ratio averages are also supplied.
            pooled = skill([r["head_rmse"] for r in part],[r["zero_head_rmse"] for r in part]) if extra[0] in keys else {}
            for k in extra:
                out[k+"_all_pairs_ratio"] = pooled.get(k)
                out[k+"_mean_case_ratio"] = avg([r[k] for r in cs]) if k in keys else None
            for hit, name in (("hits95","coverage95"),("qhits95","qcoverage95")):
                out[hit] = sum(r[hit] for r in part)
                out["cells"] = 22500 * len(part)
                assert abs(out[hit] / out["cells"] - out[name]) < 1e-12
            groups.append(out)
    return rows, cases, seeds, groups


def paired_contrasts(rows):
    lookup = {(r["setting"],r["n_head_obs"],r["case_id"],r["seed"]):r for r in rows
              if r["method"] == "joint" and r["block"] in ("A1","A2")}
    pairs, groups = [], []
    for alt, ref in [("constant018","baseline"), ("constant100","constant018"), ("constant100","baseline")]:
        for n in (0,300):
            for cid in IDS:
                for seed in SEEDS:
                    x, y = [lookup[key,n,cid,seed] for key in (alt, ref)]
                    assert x["fit_seed"] == y["fit_seed"]
                    row = dict(contrast=alt+"_minus_"+ref,n_head_obs=n,case_id=cid,scenario=x["scenario"],seed=seed)
                    for k in METRICS[:-1]:
                        row[k] = x[k]-y[k]
                    pairs.append(row)
    for label, subset in partitions(pairs, ("contrast","n_head_obs")):
        for scenario, part in subsets(subset):
            out = dict(**label,scenario=scenario)
            for k in METRICS[:-1]:
                out[k] = avg([r[k] for r in part])
                out[k+"_case_sd"] = sd([avg([r[k] for r in cr]) for _,cr in partitions(part,("case_id",))])
                out[k+"_seed_sd"] = sd([avg([r[k] for r in sr]) for _,sr in partitions(part,("seed",))])
            groups.append(out)
    return pairs, groups



def paired_case_changes(rows):
    """Changes in each case, averaged over matching optimization seeds."""
    reference = {(r["case_id"],r["seed"]):r for r in rows if r["block"]=="A1"
                 and r["method"]=="joint" and r["n_head_obs"]==0}
    changes = []
    for cid in IDS:
        for n in (300,900):
            selected = [r for r in rows if r["block"]=="A1" and r["method"]=="joint"
                        and r["n_head_obs"]==n and r["case_id"]==cid]
            out = dict(case_id=cid, scenario=selected[0]["scenario"], n_head_obs=n)
            for key in METRICS[:-1]:
                delta = [r[key]-reference[cid,r["seed"]][key] for r in selected]
                out[key] = avg(delta)
                out[key+"_seed_sd"] = sd(delta)
            changes.append(out)
    save_csv("block_a_paired_changes.csv",changes)
    counts = {n:{k:sum(r[k]<0 for r in changes if r["n_head_obs"]==n)
                 for k in ("head_rmse","k_rmse","coverage95","qcoverage95")} for n in (300,900)}
    return changes, counts


def plot_paired_changes(changes):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1,3,figsize=(11.5,6.4),sharey=True)
    fig.subplots_adjust(left=.13,right=.982,bottom=.105,top=.835,wspace=.19)
    colors = ["#156B80","#C45127"]
    ticks = np.r_[np.arange(15)+np.repeat([0,.45,.90],5),16.65]
    labels = [f"{SCENARIOS[i//5].capitalize()}  {cid}" for i,cid in enumerate(IDS)] + ["All 15"]
    for ax,key,title,factor in zip(axes, ("head_rmse","k_rmse","coverage95"),
            ("Head RMSE (m)", "ln K RMSE", "ln K 95% coverage (percentage points)"), (1,1,100)):
        values = []
        for n in (300,900):
            d = [r[key]*factor for r in changes if r["n_head_obs"]==n]
            values.append(np.array(d+[avg(d)]))
        left, right = min(0,np.min(values)), max(0,np.max(values))
        pad = (right-left)*.075
        ax.set_xlim(left-pad,right+pad)
        ax.set_ylim(ticks[-1]+.72,-.7)
        ax.axhspan(ticks[5]-.52,ticks[9]+.52,color="#f2f5f7",lw=0,zorder=0)
        ax.axhline(ticks[-1]-.86,lw=.8,color="#b9c7cf")
        ax.axvline(0,color="#455965",lw=.9,ls="--",zorder=1)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.grid(True,lw=.45,color="#d9dfe3",zorder=0)
        ys = np.vstack((ticks-.145, ticks+.145))
        ax.plot(np.array(values),ys,color="#92A4B1",lw=1.1)
        for x,y,col,marker in zip(values,ys,colors,("o","D")):
            ax.scatter(x,y,color=col,marker=marker,s=[27]*15+[50],edgecolors="white",lw=.5,zorder=3)
        ax.set_yticks(ticks,labels)
        ax.set_title(title,fontsize=10.8,pad=10,color="#182F3E",loc="left",fontweight="bold")
        ax.tick_params(labelsize=9,length=0,pad=6,colors="#344956")
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    fig.text(.015,.95,"Change from zero heads",fontsize=15,fontweight="bold",color="#182F3E")
    fig.text(.015,.907,"Each point averages three paired seeds. Negative changes indicate lower error or lower coverage.",
             fontsize=9.5,color="#445967")
    handles = [Line2D([],[],marker=marker,linestyle="none",color=col,label=label,markersize=6)
               for marker,col,label in zip(("o","D"),colors,("300 heads","900 heads"))]
    fig.legend(handles=handles,ncol=2,loc="upper right",bbox_to_anchor=(.99,.99),frameon=False,
               handletextpad=.35,columnspacing=1.3,fontsize=10)
    fig.savefig(OUT/"block_a_paired_changes.png",dpi=165,bbox_inches="tight",pad_inches=.16)
    plt.close(fig)



def summarize(fits, meta):
    verified = verify_a(fits, meta)
    rows, cases, seeds, groups = aggregate_a(fits)
    pairs, contrasts = paired_contrasts(fits)
    changes, counts = paired_case_changes(rows)
    verified["cases_with_negative_change"] = counts
    plot_paired_changes(changes)
    assert (len(rows), len(cases), len(seeds), len(groups)) == (540, 180, 240, 80)
    for name, data in [("runs",rows), ("per_case",cases), ("by_seed",seeds), ("groups",groups),
                       ("contrast_pairs",pairs), ("contrasts",contrasts)]:
        save_csv("block_a_"+name+".csv",data)
    for block in ("A1","A2","A3"):
        save_csv("block_"+block.lower()+"_groups.csv",[r for r in groups if r["block"]==block])
    write_json("block_a_summary.json",dict(protocol=meta, verification=verified,
               units="coverage fractions, width and SD in ln K, head RMSE in m, reduction in percent",
               aggregation="means of seed statistics, seed_sd across group estimates, case_sd across case means; ddof=1",
               groups=groups, contrasts=contrasts,
               per_case="block_a_per_case.csv", per_seed="block_a_by_seed.csv", paired_runs="block_a_runs.csv"))
    print("Block A verified", verified, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(read_fits("a"), json.loads((OUT/"block_a_protocol.json").read_text(encoding="utf-8")))
    else:
        summarize(*run_fits(args.resume))


if __name__ == "__main__":
    main()
