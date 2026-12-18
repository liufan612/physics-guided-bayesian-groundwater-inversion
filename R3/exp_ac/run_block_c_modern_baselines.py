"""R3 C1/C2. Standalone replay with the study Python (torch 2.9.1+cu128) and -B.
The IDW comparison and Figure 8 use different layouts. All inputs are read-only.
Use --resume after an interruption or --summarize to audit existing outputs.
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
    torch.backends.cudnn.deterministic = False  # archived PyTorch 2.9.1 default for Figure 8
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

COMMON = "common_idw"
FIG = "figure8_learned"
FIG_SEED = 20260625
N_ENS, N_ASSIM, N_MAP = 200, 4, 40
METHODS = ("joint_svi", "es_mda", "randomized_map")
C_DIR = OUT / "block_c_fields"
FIG_DIR = OUT / "figure8_fields"
C_INPUTS = OUT / "block_c_inputs"
PAPER = HERE / "legacy"
ALIGNED = RELEASE / "outputs/svi_sparse_head_highcontrast_k231_h300_aligned/figures"


@torch.no_grad()
def es_mda(t, seed):
    """Whitened observation anomalies D and latent anomalies X, both member-major.

    E @ (D.T D + (Ne-1) alpha I)^-1 @ D.T @ X is evaluated by the
    equivalent Ne by Ne solve. The perturbations and predictions change at every update.
    """
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    z = torch.randn(N_ENS, RANK, generator=rng, device=DEVICE)
    inflation = 4.
    reg = torch.eye(N_ENS, dtype=torch.float64, device=DEVICE) * ((N_ENS-1)*inflation)
    trajectory, obs_path, noise = [z], [], []
    for _ in range(N_ASSIM):
        yhat = torch.cat([t.obs(part) for part in z.split(20)])
        eps = torch.randn(yhat.shape, generator=rng, device=DEVICE)
        x = z.double()
        x = x - x.mean(0)
        y = yhat.double() / t.sigma
        d = y - y.mean(0)
        e = (t.y.double() - yhat.double()) / t.sigma + inflation**.5 * eps
        delta = (e @ d.T) @ torch.linalg.solve(d @ d.T + reg, x)
        z = (z + delta).float()
        trajectory.append(z)
        obs_path.append(yhat)
        noise.append(eps)
    return z, dict(trajectory=torch.stack(trajectory), yhat_path=torch.stack(obs_path),
                   standard_noise=torch.stack(noise))


class RandomizedMAP:
    """Forty independent least squares problems, summed for a single batched backward pass."""
    def __init__(self, target):
        self.t = target
        self.z = torch.zeros(N_MAP, RANK, device=DEVICE, requires_grad=True)
        self.z0 = torch.zeros_like(self.z)
        self.ystar = torch.zeros((N_MAP, len(target.y)), device=DEVICE)
        self.opt = torch.optim.Adam([self.z], lr=.04, capturable=True, fused=True)
        self.graph, self.costs = capture_step(self.step)

    def objective(self):
        residual = (self.t.obs(self.z) - self.ystar) / self.t.sigma
        return .5 * (residual.square().sum(1) + (self.z - self.z0).square().sum(1))

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        costs = self.objective()
        costs.sum().backward()
        self.opt.step()
        return costs.detach()

    @torch.no_grad()
    def run(self, seed):
        rng = torch.Generator(device=DEVICE).manual_seed(seed)
        self.z0.normal_(generator=rng)
        self.ystar.normal_(generator=rng).mul_(self.t.sigma).add_(self.t.y)
        self.z.copy_(self.z0)
        reset_adam(self.opt)
        self.graph.replay()
        first = self.costs.clone()
        for i in range(1, STEPS):
            self.graph.replay()
            if i == 450:
                at450 = self.costs.clone()
        return self.z.detach(), dict(z0=self.z0, ystar=self.ystar, cost_initial=first,
                                    cost_450=at450, cost_final=self.objective())


def figure_plan(data, cfg):
    # Consume all 15 cases in archive order, including intervening cases not plotted.
    rng = np.random.default_rng(FIG_SEED + 919)
    return {int(i): (pilot.choose_obs(cfg, rng, 231), pilot.choose_obs(cfg, rng, 300))
            for i in np.flatnonzero(data["split"] == "eval")}


def check_figure(ins, basis):
    cid, scenario = ins["case_id"], ins["scenario"]
    with np.load(PAPER / f"case_{cid:04d}_{scenario}_method_fields.npz") as f:
        for key in ("true", "head_true", "idw"):
            np.testing.assert_allclose(ins[key], f[key], rtol=0, atol=2e-6)
        check = {"idw_layout_max_abs_error": float(np.abs(ins["idw"] - f["idw"]).max())}
        with np.load(ALIGNED / f"case_{cid:04d}_{scenario}_fields.npz") as a:
            np.testing.assert_array_equal(f["proposed_svi"], a["svi_head"])
            np.testing.assert_array_equal(f["proposed_head"], a["head_pred"])
    if cid == 160:
        path = RELEASE / "results/svi_mcmc_benchmark/figure_source_data/benchmark_inputs.npz"
        with np.load(path) as ref:
            for key in ("k_points", "head_points", "k_values", "head_values"):
                np.testing.assert_array_equal(ins[key], ref[key])
            check["prior_max_abs_error"] = float(np.abs(ins["learned"] - ref["prior_mean"]).max())
            np.testing.assert_allclose(ins["learned"], ref["prior_mean"], atol=2e-5, rtol=1e-5)
            np.testing.assert_allclose(cpu(basis[0]).reshape(64,150,150), ref["basis"], atol=2e-5)
            np.testing.assert_allclose(cpu(basis[1]), ref["eigenvalues"], atol=2e-6)
    return check


def c_input_path(layout, cid):
    return C_INPUTS / layout / f"input_{cid:04d}.npz"


def run_fits(resume=False):
    start = time.perf_counter()
    for p in (C_DIR, FIG_DIR, C_INPUTS / COMMON, C_INPUTS / FIG):
        p.mkdir(parents=True, exist_ok=True)
    data, cfg, model, stats, original_stats, meta = load_problem()
    inverse = sparse.load_sparse_inverse_model(sparse.DEFAULT_INVERSE, DEVICE)
    meta.update(seed=SEEDS[0], n_head=300, rho=.18, lc=12, sigma_k=.20, sigma_head=.30,
                es_mda=dict(members=N_ENS, inflations=[4]*4, observation_perturbation_sd="sqrt(4) * sigma"),
                randomized_map=dict(members=N_MAP, steps=STEPS, adam_lr=.04, initialization="z0",
                                    objective="0.5 * (sum(((G(z)-ystar)/sigma)^2) + sum((z-z0)^2))"),
                inverse_checkpoint=str(sparse.DEFAULT_INVERSE.relative_to(ROOT)),
                figure_seed=FIG_SEED, figure_observations="default_rng(20260625 + 919), 231 K then 300 h for every eval case",
                figure_normalization="original six-channel stats.json for sparse_inverse_prior",
                seed_rule="20260927 + 37*case_id + 300 + method offsets 0/200000/300000; +400000 on Figure 8",
                start=datetime.now().astimezone().isoformat())
    common_basis = basis_for(cfg, 12, C_INPUTS / COMMON)
    cfg.seed = FIG_SEED
    figure_basis = basis_for(cfg, 12, C_INPUTS / FIG)
    plan = figure_plan(data, cfg)
    fig_inputs, checks = {}, {}
    for cid in REPS:
        prior = sparse.sparse_inverse_prior(inverse, data["x"][cid], data["head"][cid],
                                           data["logk"][cid], *plan[cid], original_stats, DEVICE)
        ins = case_input(data, cfg, cid, IDS.index(cid), C_INPUTS / FIG, plan, prior)
        checks[cid] = check_figure(ins, figure_basis)
        fig_inputs[cid] = ins
    meta["figure_checks"] = checks
    print("Figure 8 checks", checks, flush=True)
    cfg.seed = OBS_SEED
    t = Target(model, stats, 300)
    svi = SVIFit(t)
    rmap = RandomizedMAP(t)
    # Exclude graph capture, initialization of CUDA solvers and first-use dispatch from all timings.
    t.set_data(fig_inputs[50], fig_inputs[50]["learned"], figure_basis)
    with torch.no_grad():
        t.summarize(es_mda(t, 45)[0])
        t.summarize(svi.run(45, steps=3)[0])
        t.summarize(torch.zeros((N_MAP, RANK), device=DEVICE))
        rmap.objective()
    torch.cuda.synchronize()
    write_json("block_c_protocol.json", meta)
    rows = []
    for layout, ids, basis in [(COMMON, IDS, common_basis), (FIG, REPS, figure_basis)]:
        for pos, cid in enumerate(ids):
            if layout == COMMON:
                ins = case_input(data, cfg, cid, pos, C_INPUTS / COMMON)
            else:
                ins = fig_inputs[cid]
            t.set_data(ins, ins["idw" if layout == COMMON else "learned"], basis)
            for method, offset in zip(METHODS, (0, 200000, 300000)):
                if layout == FIG and method == "joint_svi":
                    continue  # Exact retained Figure 8 SVI fields are joined during reporting.
                seed = SEEDS[0] + 37*cid + 300 + offset + (400000 if layout == FIG else 0)
                path = C_DIR / f"{layout}_{cid:04d}_{method}.npz"
                if resume and path.exists():
                    with np.load(path) as f:
                        v = dict(f)
                    elapsed = float(v["seconds"])
                    assert int(v["fit_seed"]) == seed
                else:
                    solve = {"joint_svi": lambda: svi.run(seed),
                             "es_mda": lambda: es_mda(t, seed),
                             "randomized_map": lambda: rmap.run(seed)}[method]
                    v, elapsed = timed(t, solve)
                    save_npz(path, **v, case_id=cid, method=method, layout=layout, fit_seed=seed,
                             seconds=elapsed, rho=.18, lc=12, sigma_k=.2, sigma_h=.3)
                rows.append(dict(layout=layout, case_id=cid, scenario=ins["scenario"], method=method,
                                 prior="idw" if layout == COMMON else "sparse_inverse_prior",
                                 seed=SEEDS[0], fit_seed=seed, n_k_obs=231, n_head_obs=300,
                                 members=len(v["z"]), steps=N_ASSIM if method == "es_mda" else STEPS,
                                 **scores(ins, v), seconds=elapsed, fields=rel(path)))
                save_csv("block_c_fits.csv", rows)
                print(f"{len(rows)}/51  {layout} {cid} {method}  {elapsed:.3f}s  K RMSE {rows[-1]['k_rmse']:.6f} "
                      f"head RMSE {rows[-1]['head_rmse']:.6f}  elapsed {time.perf_counter()-start:.1f}s", flush=True)
    assert len(rows) == 51
    meta.update(end=datetime.now().astimezone().isoformat(), fits=len(rows),
                fit_seconds=sum(r["seconds"] for r in rows),
                peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20)
    write_json("block_c_protocol.json", meta)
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


def es_audit(v, y, sigma):
    """Recheck the four latent updates with full 531 x 531 observation-space equations."""
    path, predicted, eps = v["trajectory"], v["yhat_path"], v["standard_noise"]
    assert path.shape == (5, 200, 64) and predicted.shape == eps.shape == (4, 200, 531)
    assert not any(np.array_equal(eps[i],eps[i-1]) for i in range(1,4))
    np.testing.assert_array_equal(v["z"], path[-1])
    deltas = []
    for k in range(4):
        x, d = path[k].astype(float), predicted[k].astype(float)
        dx, dd = x-x.mean(0), d-d.mean(0)
        c_zy = dx.T @ dd / (N_ENS - 1)
        c_yy = dd.T @ dd / (N_ENS - 1)
        gain = np.linalg.solve(c_yy + 4*np.diag(sigma**2), c_zy.T)
        replay = x + (y + 2*sigma*eps[k] - d) @ gain
        deltas.append(float(np.max(np.abs(replay - path[k+1]))))
    assert max(deltas) < 2e-5, deltas
    return max(deltas)


@torch.no_grad()
def forward_check(model, stats, ins, mu, basis, values):
    """Replay saved z through the released network independently of the captured target buffers."""
    b, v = basis
    scale = .18 * v.sqrt() / torch.sqrt(v.sum() + 1e-8)
    def rerun(draws, batch):
        out = []
        for z in cuda(draws).split(batch):
            k = cuda(mu)[None] + ((z * scale) @ b).view(-1,150,150)
            x = torch.empty(len(z), 6, 150, 150, device=DEVICE)
            x[:,0] = k
            x[:,1:] = cuda(ins["x_other"])
            xm = torch.tensor(stats["x_mean"], device=DEVICE, dtype=x.dtype)
            xs = torch.tensor(stats["x_std"], device=DEVICE, dtype=x.dtype)
            pred = model((x - xm[None,:,None,None]) / xs[None,:,None,None])[:,0]
            out.append((k,pred*stats["head_std"] + stats["head_mean"]))
        return tuple(torch.cat(p) for p in zip(*out))
    k, h = rerun(values["z"], 20)
    errors = []
    for key, x in (("logk", k), ("head", h)):
        for tag, a in (("_mean", x.mean(0)), ("_sd", x.std(0, correction=0))):
            difference = float(np.max(np.abs(cpu(a) - values[key+tag])))
            errors.append(difference)
            assert difference < 5e-5, (key, tag, difference)
    cost_error = 0.
    if "z0" in values:
        assert values["z0"].shape == (40,64) and values["ystar"].shape == (40,531)
        idx_k, idx_h = ins["k_points"], ins["head_points"][:300]
        for key, draws in (("cost_initial", values["z0"]), ("cost_final", values["z"])):
            k, h = rerun(draws, 40)
            yhat = np.column_stack((cpu(k)[:,idx_k[:,0],idx_k[:,1]], cpu(h)[:,idx_h[:,0],idx_h[:,1]]))
            eps = (yhat.astype(float)-values["ystar"]) / np.r_[np.full(231,.20), np.full(300,.30)]
            result = .5 * ((draws.astype(float)-values["z0"])**2).sum(1) + .5*(eps**2).sum(1)
            cost_error = max(cost_error,float(np.max(abs(values[key]-result)/result)))
        assert cost_error < 2e-5, cost_error
    return max(errors), cost_error


def verify_c(rows, meta):
    keys = {(r["layout"], r["case_id"], r["method"]) for r in rows}
    assert keys == ({(COMMON,c,m) for c in IDS for m in METHODS} | {(FIG,c,m) for c in REPS for m in METHODS[1:]})
    assert len(rows) == len({r["fields"] for r in rows}) == 51
    data, cfg, model, stats, _, _ = load_problem()
    plan = figure_plan(data, cfg)
    diagnostics, field_errors, gains, costs = [], [], [], []
    projection = {}
    for layout, ids, seed in ((COMMON, IDS, OBS_SEED), (FIG, REPS, FIG_SEED)):
        basis = basis_np(C_INPUTS / layout / f"basis_{seed}_lc12.npz")
        b_gpu = cuda(basis[0]).flatten(1), cuda(basis[1])
        for pos, cid in enumerate(ids):
            with np.load(c_input_path(layout,cid)) as f:
                ins = dict(f)
            if layout == COMMON:
                rng = np.random.default_rng(OBS_SEED + pos*1009)
                kp, hp = pilot.choose_obs(cfg,rng,231), pilot.choose_obs(cfg,rng,900)
                mu = ins["idw"]
            else:
                kp, hp = plan[cid]
                mu = ins["learned"]
                check_figure(ins, b_gpu)
                # An archived posterior mean minus its prior must be in the 64-mode span.
                with np.load(PAPER / f"case_{cid:04d}_{str(ins['scenario'])}_method_fields.npz") as f:
                    residual = (f["proposed_svi"].astype(float) - mu).ravel()
                modes = basis[0].reshape(64,-1).astype(float)
                coef = np.linalg.lstsq(modes.T, residual, rcond=None)[0]
                projection[cid] = float(np.max(np.abs(residual - coef @ modes)))
                assert projection[cid] < 5e-6
            np.testing.assert_array_equal(kp,ins["k_points"])
            np.testing.assert_array_equal(hp,ins["head_points"])
            np.testing.assert_array_equal(data["logk"][cid],ins["true"])
            np.testing.assert_array_equal(data["head"][cid],ins["head_true"])
            np.testing.assert_array_equal(ins["true"][tuple(kp.T)],ins["k_values"])
            np.testing.assert_array_equal(ins["head_true"][tuple(hp.T)],ins["head_values"])
            y = np.r_[ins["k_values"],ins["head_values"][:300]].astype(float)
            sigma = np.r_[np.full(231,.2),np.full(300,.3)].astype(np.float32).astype(float)
            for r in (r for r in rows if r["case_id"]==cid and r["layout"]==layout):
                assert (r["n_k_obs"],r["n_head_obs"]) == (231,300)
                assert (r["members"],r["steps"]) == dict(joint_svi=(200,500),es_mda=(200,4),randomized_map=(40,500))[r["method"]]
                v = check_field(r, ins, mu, basis, .18)
                assert str(v["layout"]) == layout and str(v["method"]) == r["method"]
                err, cost = forward_check(model, stats, ins, mu, b_gpu, v)
                field_errors.append(err)
                if r["method"] == "es_mda":
                    gains.append(es_audit(v,y,sigma))
                elif r["method"] == "randomized_map":
                    costs.append(cost)
                    init, old, end = v["cost_initial"], v["cost_450"], v["cost_final"]
                    diagnostics.append(dict(layout=layout, case_id=cid, members=N_MAP, decreased=int(np.sum(end<init)),
                                            initial_mean=avg(init), after450_mean=avg(old), final_mean=avg(end),
                                            last50_max_relative_change=float(np.max(np.abs(end-old)/old)),
                                            prior_target_sd=sd(v["z0"].ravel()),
                                            standardized_perturbation_sd=sd(((v["ystar"]-y)/sigma).ravel()),
                                            max_relative_objective_replay_error=cost))
    assert len(gains)==len(costs)==18
    save_csv("block_c_randomized_map_diagnostics.csv",diagnostics)
    return dict(common_idw_fits=45, additional_figure8_fits=6, scored_cells_per_fit=22500,
                verified_grids=len(field_errors), max_abs_mean_or_sd_replay_error=max(field_errors),
                observation_space_es_updates=len(gains)*4, max_abs_es_latent_update_difference=max(gains),
                independent_map_targets=len(costs)*40,
                map_members_improved=sum(x["decreased"] for x in diagnostics),
                max_relative_map_objective_replay_error=max(costs),
                largest_map_relative_change_over_last_50_steps=max(x["last50_max_relative_change"] for x in diagnostics),
                figure_checks=meta["figure_checks"], learned_prior_projection_max_error=projection)


def aggregate_c(rows):
    groups = []
    for label, subset in partitions(rows, ("layout","method","prior","members","steps")):
        for scenario, part in subsets(subset):
            out = dict(**label, scenario=scenario, n_cases=len(part))
            for key in METRICS:
                out[key] = avg([r[key] for r in part])
                out[key+"_case_sd"] = sd([r[key] for r in part])
            out["cells"] = 22500*len(part)
            for key, hit in [("coverage95","hits95"), ("qcoverage95","qhits95")]:
                out[hit] = sum(r[hit] for r in part)
                assert abs(out[hit]/out["cells"] - out[key]) < 1e-12
            groups.append(out)
    return groups


LEGACY = [("IDW","idw","idw_head"), ("GP kriging","gp_kriging","gp_head"),
          ("ES","ensemble","ensemble_head"), ("PINN-MAP","pinn_map","pinn_head"),
          ("Joint SVI","proposed_svi","proposed_head")]
DISPLAY = {"joint_svi":"Joint SVI","es_mda":"ES-MDA","randomized_map":"Randomized MAP"}


def figure_fields(rows):
    result = []
    for cid in REPS:
        with np.load(c_input_path(FIG,cid)) as f:
            ins = dict(f)
        s = str(ins["scenario"])
        filename = f"case_{cid:04d}_{s}_method_fields.npz"
        with np.load(PAPER / filename) as f:
            arrays = dict(f)
        with np.load(ALIGNED / f"case_{cid:04d}_{s}_fields.npz") as f:
            arrays["proposed_sd"] = f["sd"]
        arrays.update(sparse_inverse_prior=ins["learned"], k_points=ins["k_points"], head_points=ins["head_points"])
        output = FIG_DIR / filename
        for display, kkey, hkey in LEGACY:
            kr, k2 = field_scores(arrays["true"],arrays[kkey])
            hr, h2 = field_scores(arrays["head_true"],arrays[hkey])
            sd_k = cov = None
            if kkey=="proposed_svi":
                sd_k = avg(arrays["proposed_sd"])
                cov = avg(np.abs(arrays["true"].astype(float)-arrays[kkey]) <= 1.96*arrays["proposed_sd"].astype(float))
            result.append(dict(case_id=cid, scenario=s, method=display, source="archived", k_rmse=kr, k_r2=k2,
                               head_rmse=hr, head_r2=h2, k_sd=sd_k, coverage95=cov, qcoverage95=None, seconds=None,
                               fields=rel(output)))
        for r in (r for r in rows if r["layout"] == FIG and r["case_id"] == cid):
            method = r["method"]
            with np.load(OUT / r["fields"]) as f:
                for suffix, field in [("","logk_mean"),("_sd","logk_sd"),("_head","head_mean"),
                                      ("_head_sd","head_sd"),("_q025","q025"),("_q975","q975")]:
                    arrays[method+suffix] = f[field]
            result.append(dict(case_id=cid, scenario=s, method=DISPLAY[method], source="new learned prior",
                               **{k:r[k] for k in ("k_rmse","k_r2","head_rmse","head_r2","k_sd","coverage95",
                                                    "qcoverage95","seconds")}, fields=rel(output)))
        save_npz(output, **arrays)
        with np.load(output) as f:
            assert all(f[k].shape == (150,150) for k in ("true","head_true","es_mda","randomized_map",
                                                        "es_mda_sd","randomized_map_sd","proposed_svi"))
    assert len(result)==21
    save_csv("block_c_figure8_metrics.csv",result)
    return result



def preview_figure(table_rows):
    """Keep the archive's six-field, row-specific display limits when adding two columns."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    columns = [("Truth","true"),("IDW","idw"),("GP kriging","gp_kriging"),("ES","ensemble"),
               ("PINN-MAP","pinn_map"),("Joint SVI","proposed_svi"),("ES-MDA","es_mda"),
               ("Randomized MAP","randomized_map")]
    fig = plt.figure(figsize=(15.2,5.85),facecolor="white")
    grid = fig.add_gridspec(3,9,width_ratios=[1]*8+[.055],wspace=.075,hspace=.14,
                            left=.072,right=.953,bottom=.036,top=.915)
    for row,cid in enumerate(REPS):
        entry = next(r for r in table_rows if r["case_id"]==cid)
        with np.load(OUT / entry["fields"]) as data:
            stack = np.stack([data[k] for _, k in columns[:6]])
            vmin,vmax = np.percentile(stack, (2,98))
            for col,(title,key) in enumerate(columns):
                ax = fig.add_subplot(grid[row,col])
                im = ax.imshow(data[key],vmin=vmin,vmax=vmax,cmap="viridis",
                               origin="upper",interpolation="nearest",aspect="equal")
                if not row:
                    ax.set_title(title,fontsize=10.8,pad=8,fontweight="bold",color="#192A36")
                if not col:
                    ax.set_ylabel(["Smooth","Mixed-scale","Channelized"][row]+f"\nCase {cid}",
                                  rotation=0,labelpad=9,ha="right",va="center",fontsize=10,color="#192A36")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_linewidth(.43)
                    spine.set_edgecolor("#293a42")
            cax = fig.add_subplot(grid[row,8])
            cb = fig.colorbar(im,cax=cax)
            cb.locator = MaxNLocator(5)
            cb.update_ticks()
            cb.ax.tick_params(labelsize=8,length=2.5,width=.5,pad=3)
            cb.outline.set_linewidth(.45)
            if not row:
                cax.set_title("ln K",fontsize=10,pad=8)
    fig.savefig(OUT / "Figure8_comparison_preview.png",dpi=180,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)


def summarize(rows, meta):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    verified = verify_c(rows,meta)
    groups = aggregate_c(rows)
    save_csv("block_c_groups.csv",groups)
    figure = figure_fields(rows)
    preview_figure(figure)
    write_json("block_c_summary.json",dict(protocol=meta, verification=verified,
               units="coverage fractions, head RMSE in m, timing in s per case, SD across cases with ddof=1",
               common_idw=[r for r in groups if r["layout"]==COMMON],
               figure8_learned=[r for r in groups if r["layout"]==FIG],
               figure8_all_panels=figure, fits=rows))
    print("Block C verified",verified,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(read_fits("c"), json.loads((OUT/"block_c_protocol.json").read_text(encoding="utf-8")))
    else:
        summarize(*run_fits(args.resume))


if __name__ == "__main__":
    main()
