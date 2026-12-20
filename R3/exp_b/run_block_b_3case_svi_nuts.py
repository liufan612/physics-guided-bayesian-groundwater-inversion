"""Fit the smooth and mixed targets, replay all three cases and measure MF6 time."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "runs"
OUT.mkdir(exist_ok=True)
CACHE = OUT / ".cache"
CACHE.mkdir(exist_ok=True)
for var in ("MPLCONFIGDIR", "CUDA_CACHE_PATH", "TORCH_HOME", "TEMP", "TMP",
            "TMPDIR", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR"):
    os.environ[var] = str(CACHE)
os.environ.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
import numpy as np

RELEASE = ROOT / "WR_rebuild"
SCRIPTS = RELEASE / "scripts"
sys.path.insert(0, str(SCRIPTS))
SOURCE = RELEASE / "outputs/mf6_highcontrast_physics_surrogate"
ARCH = RELEASE / "results/svi_mcmc_benchmark"
CFG = RELEASE.parent / "configs/synthetic_forward.json"
import shutil
MF6 = Path(shutil.which(os.environ.get("MF6_EXE", "mf6")) or os.environ.get("MF6_EXE", "mf6")).resolve()
CASES = {50: "smooth", 105: "mixed", 160: "stripe"}
SEED = 20260625
RUNS = OUT / "benchmark"


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def js(path):
    return json.loads(read(path))


def case_dir(cid):
    return ARCH if cid == 160 else RUNS / f"{CASES[cid]}_{cid}"


def fit(resume):
    # The release handles all optimizer, observation, prior, and MCMC settings.
    # No working files or figures are created in the release.
    for cid in (50, 105):
        dest = case_dir(cid)
        if resume and (dest / "benchmark_config.json").exists():
            saved = js(dest / "benchmark_config.json")
            if saved["target"]["case_id"] != cid or saved["seed"] != SEED:
                raise ValueError(f"Incompatible partial fit at {dest}")
            if all((dest / fname).exists() for fname in
                   ("comparison_summary.csv", "posterior_samples_mcmc.npz", "mcmc_metrics.json")):
                print("Completed fit on disk", cid, flush=True)
                continue
        cmd = [sys.executable, "-B", "-u", str(SCRIPTS / "run_svi_mcmc_benchmark.py"),
               "--case-id", str(cid), "--scenario", CASES[cid], "--out-dir", str(dest),
               "--svi-steps", "500", "--svi-samples", "5000", "--chains", "4",
               "--warmup-steps", "1000", "--mcmc-samples-per-chain", "2000",
               "--common-draws", "5000", "--seed", str(SEED), "--skip-figures"]
        if resume:
            cmd.append("--resume")
        with (OUT / f"fit_{cid}.log").open("a", encoding="utf-8") as fh:
            print(datetime.now().isoformat(), subprocess.list2cmdline(cmd), file=fh, flush=True)
            print("Sequential GPU fit", cid, flush=True)
            subprocess.run(cmd, cwd=OUT, stdout=fh, stderr=subprocess.STDOUT, check=True)
            print(datetime.now().isoformat(), "completed", cid, file=fh)


FORWARD = OUT / "mf6_timing.json"


def relative(path):
    return os.path.relpath(Path(path).resolve(), OUT).replace("\\", "/")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)
                    + "\n", encoding="utf-8")


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def diff(x, y, tol, label):
    a, b = np.asarray(x), np.asarray(y)
    require(a.shape == b.shape, f"Shape mismatch {label}")
    value = float(np.abs(a.astype(float) - b).max())
    require(value <= tol, f"{label}: max difference {value} exceeds {tol}")
    return value


def score(truth, pred):
    truth = np.asarray(truth, dtype=np.float64)
    sq = np.square(np.asarray(pred, dtype=np.float64) - truth).sum()
    return float(np.sqrt(sq / truth.size)), float(1 - sq / np.square(truth - truth.mean()).sum())


def fresh_workspace(parent, stem):
    # The release cleans pre-existing solver directories. Use a new parent every time.
    path = parent / (stem + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    require(path.resolve().is_relative_to(OUT), "solver path outside exp_b")
    path.mkdir(parents=True, exist_ok=False)
    return path


def time_forward(resume):
    """Measure the requested three calls inside an actual 165-case generation."""
    if resume and FORWARD.exists():
        require(js(FORWARD)["normal_terminations"] == 165, "incomplete dataset timing")
        return
    require(MF6.is_file(), "Set MF6_EXE or put mf6 on PATH")
    import flopy
    import generate_synthetic_data as generator
    import run_mf6_pilot_experiments as pilot

    cfg = generator.Config(**js(CFG))
    require(cfg.seed == SEED and cfg.epochs == 220 and cfg.n_train_per_scenario == 50
            and cfg.n_eval_per_scenario == 5 and list(cfg.scenarios) == list(CASES.values()), "config")
    reference = pilot.load_dataset_from_dir(SOURCE)
    ws = fresh_workspace(OUT / "tmp", "generation")
    write_json(ws / "config.json", js(CFG))
    generator.set_seed(cfg.seed)
    calls = []
    run = pilot.run_mf6_case

    def timed(k, left, rch, wells, config, exe, path):
        cid = len(calls)
        require(path.resolve().is_relative_to(ws) and not path.exists(), "fresh local solver folder")
        t0 = time.perf_counter()
        h = run(k, left, rch, wells, config, exe, path)
        seconds = time.perf_counter() - t0
        calls.append(dict(case_id=cid, scenario=str(reference["scenario"][cid]),
                          split=str(reference["split"][cid]), representative=cid in CASES,
                          wells=len(wells), forward_s=seconds, folder=relative(path)))
        if cid in CASES or cid % 25 == 0:
            print("MF6", cid, calls[-1]["scenario"], f"{seconds:.4f} s", flush=True)
        return h

    pilot.run_mf6_case = timed
    try:
        t0 = time.perf_counter()
        produced = generator.generate_dataset(cfg, MF6.resolve(), ws)
        batch = time.perf_counter() - t0
    finally:
        pilot.run_mf6_case = run
    require(len(calls) == 165, "incomplete MF6 generation")
    for key in ("case_id", "scenario", "split"):
        require(np.array_equal(reference[key], produced[key]), key)
    # The release generator now refits normalization on train. Never replace the fitted
    # normalizers of a frozen checkpoint with the output of this timing run.
    checks = {key: diff(reference[key], produced[key], tol, key)
              for key, tol in (("x", 1e-5), ("logk", 1e-5), ("head", 1e-4))}
    for row in calls:
        cid = row["case_id"]
        path = OUT / row["folder"]
        listing = (path / "mfsim.lst").read_text(encoding="ascii", errors="replace")
        require("Normal termination of simulation" in listing, f"MF6 termination {cid}")
        row["head_rmse_vs_archive_m"] = score(reference["head"][cid], produced["head"][cid])[0]
        row["normal_termination"] = True
        row["mf6_reported_time"] = listing.rsplit("Elapsed run time:", 1)[-1].splitlines()[0].strip()
    reps = [calls[i] for i in CASES]
    require(all(x["scenario"] == CASES[x["case_id"]] for x in reps), "timing case identity")
    fsum = sum(x["forward_s"] for x in calls)
    projection = 55 * sum(x["forward_s"] for x in reps)
    training_time = js(HERE / "mf6_timing.json")["archived_retraining_s"]
    summary = dict(
        configuration=relative(CFG), generator=relative(SCRIPTS / "generate_synthetic_data.py"),
        solver=relative(MF6), flopy=flopy.__version__, folder=relative(ws),
        timestamp=datetime.now().astimezone().isoformat(), representative_calls=reps,
        normal_terminations=len(calls), raw_array_max_abs_differences=checks,
        mean_three_forward_s=projection / 165, projected_165_forward_s=projection,
        measured_165_forward_sum_s=fsum, measured_mean_forward_s=fsum / 165,
        measured_generation_total_s=batch, generation_overhead_s=batch - fsum,
        full_generation_scope="Input generation, 165 FloPy setups, writes, serial MF6 runs, "
                              "head reads, stacking, stats and compressed dataset output.",
        per_forward_scope="run_mf6_case wall time including FloPy, file I/O, MF6 and head read.",
        training_evidence=relative(HERE / "mf6_timing.json"), archived_retraining_s=training_time,
        epochs=220, training_cases=150, selection_cases=15,
        offline_by_projection_s=projection + training_time,
        offline_forward_sum_plus_training_s=fsum + training_time,
        offline_full_s=batch + training_time,
        training_scope="Archived RTX 5060 retraining on the saved dataset. Original training wall time unknown.")
    table(OUT / "mf6_all_165.csv", calls)
    table(OUT / "mf6_three_cases.csv", reps)
    write_json(FORWARD, summary)
    print("Measured generation, projection, training (s)", batch, projection, training_time, flush=True)


def checked_inputs(cid, dataset, benchmark, inverse=None, device=None):
    """Use the exact arrays of the fitted posterior. Never substitute another observation seed."""
    folder = case_dir(cid)
    cfg = js(folder / "benchmark_config.json")
    ref = js(ARCH / "benchmark_config.json")
    t = cfg["target"]
    identity = {k: v for k, v in t.items() if k not in ("case_id", "scenario", "dataset_index", "shared_hashes")}
    require(all(ref["target"][k] == v for k, v in identity.items()), "posterior settings")
    require(all(ref[k] == cfg[k] for k in ("svi", "mcmc", "seed", "common_analysis_draws_requested")),
            "inference settings")
    require(cfg["target_identity_verified"] and cfg["svi_target_checksum"] == cfg["mcmc_target_checksum"],
            "unmatched targets")
    ix = benchmark.find_case_index(dataset, cid, CASES[cid])
    require((t["case_id"], t["scenario"], t["dataset_index"]) == (cid, CASES[cid], ix), "target identity")
    hashes = t["shared_hashes"]
    for key in ("dataset", "surrogate_checkpoint", "inverse_prior_checkpoint", "basis", "eigenvalues"):
        require(hashes[key] == ref["target"]["shared_hashes"][key], f"common component {key}")
    inp = arrays(folder / "figure_source_data/benchmark_inputs.npz")
    pilot_cfg = benchmark.make_config("journal_highcontrast_train")
    pilot_cfg.seed = SEED
    kp, hp = benchmark.reproduce_matched_observations(dataset, pilot_cfg, ix, 231, 300, SEED)
    for name, label, pts in (("logk", "k", kp), ("head", "head", hp)):
        truth = inp["truth_" + name]
        require(np.array_equal(truth, dataset[name][ix]) and truth.shape == (150, 150), "truth")
        require(np.array_equal(pts, inp[label + "_points"]) and
                np.array_equal(truth[tuple(pts.T)], inp[label + "_values"]), "observations")
    require(inp["basis"].shape == (64, 150, 150) and inp["eigenvalues"].shape == (64,), "basis")
    for key in ("basis", "eigenvalues", "prior_mean", "truth_logk", "truth_head"):
        require(benchmark.sha256_array(inp[key]) == hashes[key], f"fitted input {key}")
    inp["x_template"] = dataset["x"][ix].astype(np.float32)
    checks = dict(target_checksum=cfg["svi_target_checksum"], folder=relative(folder),
                  hardware=cfg["hardware"], matched_observation_locations_and_values=True)
    if inverse is not None:
        prior = benchmark.sparse_inverse_prior(inverse, inp["x_template"], inp["truth_head"],
                                              inp["truth_logk"], kp, hp, dataset["stats"], device)
        checks["prior_recomputed_max_abs"] = diff(prior, inp["prior_mean"], 2e-5, "prior replay")
    return inp, checks


def make_target(benchmark, net, stats, inp, device):
    import torch
    t = benchmark.SharedPosteriorTarget(
        net.to(device), inp["x_template"], inp["prior_mean"], inp["truth_logk"], inp["truth_head"],
        inp["k_points"], inp["head_points"], stats, torch.from_numpy(inp["basis"]),
        torch.from_numpy(inp["eigenvalues"]), 64, 0.18, 0.20, 0.30, device)
    require(not net.training and all(not p.requires_grad for p in net.parameters()), "unfrozen surrogate")
    return t


def summarize(truth, maps, prefix):
    mu, sd, lo, hi = maps
    require(maps.shape == (4, 150, 150) and np.isfinite(maps).all() and (lo <= hi).all(), prefix)
    rmse, r2 = score(truth, mu)
    hit = (lo <= truth) & (truth <= hi)
    zhit = np.abs(mu - truth) <= 1.96 * sd
    return {prefix + "_" + k: v for k, v in dict(
        rmse=rmse, r2=r2, mean_sd=float(sd.mean()),
        width95=float((hi - lo).mean()), coverage95=float(hit.mean()), covered95=int(hit.sum()),
        gaussian_width95=float(3.92 * sd.mean()), gaussian_coverage95=float(zhit.mean()),
        gaussian_covered95=int(zhit.sum())).items()}


def map_arrays(maps, prefix):
    return {prefix + "_" + name: arr for name, arr in zip(("mean", "sd", "q025", "q975"), maps)}


def draw_maps(n, f, device):
    import torch
    blocks = []
    levels = torch.tensor([.025, .975], dtype=torch.float64, device=device)
    for start in range(0, 22500, 512):
        v = f(slice(start, min(start + 512, 22500))).double()
        require(v.shape[0] == n, "draw count")
        qlo, qhi = torch.quantile(v, levels, dim=0, interpolation="linear")
        blocks.append(torch.stack((v.mean(0), v.std(0, correction=0), qlo, qhi)))
    return torch.cat(blocks, dim=1).cpu().numpy().reshape(4, 150, 150)


def propagate(target, z):
    """Capture every prediction inside the released batch-of-four predictor, before averaging."""
    import torch
    device = target.device
    with torch.inference_mode():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = len(z)
        heads = torch.empty((n, 22500), device=device, dtype=torch.float32)
        cursor = 0

        def capture(module, inputs, output):
            nonlocal cursor
            raw = output[:, 0] * target.head_std + target.head_mean
            heads[cursor:cursor + len(raw)] = raw.flatten(1)
            cursor += len(raw)

        handle = target.surrogate.register_forward_hook(capture)
        try:
            reduced, count = target.predict_heads(z, batch_size=4)
        finally:
            handle.remove()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        require(cursor == count == n == 5000, "incomplete prediction")
        scaled = torch.from_numpy(z).to(device) * target.coefficient_scale
        basis, prior = target.basis.flatten(1), target.prior_mean.flatten()
        km = draw_maps(n, lambda sl: prior[sl] + scaled @ basis[:, sl], device)
        hm = draw_maps(n, lambda sl: heads[:, sl], device)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return km, hm, reduced, dict(propagated_draws=cursor, forward_replay_s=t1-t0,
                                    full_summary_replay_s=elapsed)


def diagnostics(cid, z, mm, bench, dest):
    import torch
    folder = case_dir(cid)
    require(z.shape == (4, 2000, 64) and np.isfinite(z).all(), "NUTS shape")
    chains = []
    for i in range(4):
        record = js(folder / f"chain_metrics/chain_{i+1:02d}.json")
        raw = arrays(folder / f"posterior_samples_mcmc_chain{i+1:02d}.npz")
        require(np.array_equal(z[i], raw["z"]) and
                len(raw["divergence_indices"]) == record["divergence_count"] and
                record["seed"] == SEED + 1000 + i*101 and record["warmup_steps"] == 1000 and
                record["retained_samples"] == 2000 and record["target_accept_probability"] == 0.8
                and record["max_tree_depth"] == 10, f"retained chain {cid}/{i+1}")
        chains.append(record)
    for key, field in (("pi_unet_inference_evaluations", "pi_unet_inference_evaluations"),
                       ("wall_seconds", "sequential_chain_wall_seconds"),
                       ("divergence_count", "divergence_count")):
        require(math.isclose(sum(x[key] for x in chains), mm[field]), key)
    allz = torch.from_numpy(z)
    rhat = bench.split_gelman_rubin(allz, chain_dim=0, sample_dim=1).numpy()
    ess = bench.effective_sample_size(allz, chain_dim=0, sample_dim=1).numpy()
    corr = np.corrcoef(z.reshape(-1, 64), rowvar=False)
    off = np.abs(corr[np.triu_indices(64, k=1)])
    require(np.isfinite(rhat).all() and np.isfinite(ess).all() and np.isfinite(off).all(), "diagnostics")
    diff(corr, np.load(folder / "figure_source_data/mcmc_latent_correlation.npy"), 1e-6, "correlations")
    diff(rhat.max(), mm["r_hat_max"], 1e-5, "split R-hat")
    diff(ess.min(), mm["ess_min"], 0.1, "ESS")
    np.savez_compressed(dest / "nuts_diagnostics.npz", split_rhat=rhat, ess=ess, correlation=corr)
    return dict(max_rhat=float(rhat.max()), min_ess=float(ess.min()),
                divergences=mm["divergence_count"], max_abs_latent_corr=float(off.max()),
                mean_abs_latent_corr=float(off.mean()), latent_pairs=len(off),
                rhat_ge_1_01=int((rhat >= 1.01).sum()), retained=8000,
                warmup_s=mm["warmup_seconds_total"], sampling_s=mm["sampling_seconds_total"])


def replay():
    import torch
    import run_svi_mcmc_benchmark as bench
    device = torch.device("cuda")
    require(torch.cuda.is_available(), "CUDA is required for this replay")
    dataset = bench.load_dataset_from_dir(SOURCE)
    cfg = bench.make_config("journal_highcontrast_train")
    net, _ = bench.load_surrogate(dataset, cfg, SOURCE)
    stats = bench.load_surrogate_stats(SOURCE, device)
    inverse = bench.load_sparse_inverse_model(bench.DEFAULT_INVERSE, device)
    archive_hashes = js(ARCH / "benchmark_config.json")["target"]["shared_hashes"]
    for key, path in (("dataset", SOURCE / "data/mf6_pilot_dataset.npz"),
                      ("inverse_prior_checkpoint", bench.DEFAULT_INVERSE),
                      ("surrogate_checkpoint", SOURCE / "checkpoints/mf6_pilot_unet.pt")):
        expected = {archive_hashes[key]}
        # The release repacks the same six .npy members to keep the NPZ below 50 MB.
        if key == "dataset" and archive_hashes[key] == "0bbec9214af5c6fa665d79d07e472ad1c50d2e2ddcfe7da4b2638459fc040896":
            expected.add("d09f408e64f62d0f39e369e4495c6aa8423aed15b04118ae394878fbee49f6ea")
        require(bench.sha256_file(path) in expected, "frozen source changed: " + key)
    rows, diag, verification = [], [], {}
    for cid, name in CASES.items():
        folder = case_dir(cid)
        out = RUNS / f"{name}_{cid}" / "replay"
        out.mkdir(parents=True, exist_ok=True)
        inp, checks = checked_inputs(cid, dataset, bench, inverse, device)
        target = make_target(bench, net, stats, inp, device)
        post = arrays(folder / "figure_source_data/posterior_field_summaries.npz")
        rec = {r["method"]: r for r in read_table(folder / "comparison_summary.csv")}
        marginal = read_table(folder / "figure_source_data/latent_marginals.csv")
        sm, mm = js(folder / "svi_metrics.json"), js(folder / "mcmc_metrics.json")
        require(sm["iterations"] == 500 and sm["seed"] == SEED + 100 and sm["learning_rate"] == .035
                and sm["guide"] == "diagonal Gaussian" and int(post["common_draws"].item()) == 5000,
                "SVI settings")
        speed = mm["sequential_chain_wall_seconds"] / sm["inference_wall_seconds"]
        rng = np.random.default_rng(SEED + 9117)
        for method, prefix, rawname, metrics in (("SVI", "svi", "SVI", sm), ("NUTS", "mcmc", "MCMC", mm)):
            z = arrays(folder / f"posterior_samples_{prefix}.npz")["z"]
            if method == "SVI":
                require(z.shape == (5000, 64) and np.isfinite(z).all(), "SVI draws")
                ds = {}
                seconds = sm["inference_wall_seconds"]
            else:
                ds = diagnostics(cid, z, mm, bench, out)
                diag.append(dict(case_id=cid, scenario=name, **ds))
                seconds = mm["sequential_chain_wall_seconds"]
            raw = z.reshape(-1, 64)
            ids = rng.choice(len(raw), 5000, replace=False)
            for mode in (0, 32, 63):
                vals = [r for r in marginal if r["method"] == rawname and int(r["latent_index_zero_based"]) == mode]
                vals.sort(key=lambda r: int(r["draw"]))
                require(np.array_equal(raw[ids, mode], [float(r["value"]) for r in vals]), "draw selection")
            km, hm, reduced, timing = propagate(target, raw[ids])
            row = dict(case_id=cid, scenario=name, method=method,
                       inference_source="archived" if cid == 160 else "fresh", cells=22500,
                       **summarize(inp["truth_logk"], km, "lnK"), **summarize(inp["truth_head"], hm, "head"),
                       online_s=seconds, online_surrogate_evals=metrics["pi_unet_inference_evaluations"],
                       online_nuts_over_svi=speed, **timing, **ds)
            r = rec[rawname]
            row["release_summary_s"] = float(r["postprocess_wall_seconds"])
            require(int(r["posterior_predictive_candidate_evaluations"]) == 5000 and
                    int(r["PI_U_Net_inference_evaluations"]) == row["online_surrogate_evals"], "eval counts")
            ck = dict(modes_0_32_63_checked=5000,
                      mean_lnK_max_abs=diff(km[0], post[prefix + "_mean_logk"], 3e-6, "ln K mean"),
                      sd_lnK_max_abs=diff(km[1], post[prefix + "_sd_logk"], 1e-6, "ln K SD"),
                      head_max_abs_m=diff(hm[0], post[prefix + "_mean_head"], 1e-4, "mean head"),
                      batch_mean_max_abs_m=diff(reduced, post[prefix + "_mean_head"], 1e-4, "reduced head"))
            for k, key in (("lnK_rmse", "lnK_RMSE"), ("head_rmse", "head_RMSE"),
                           ("lnK_r2", "lnK_R2"), ("head_r2", "head_R2"),
                           ("lnK_width95", "mean_95_interval_width_lnK"), ("lnK_mean_sd", "mean_posterior_SD_lnK")):
                ck[k + "_delta"] = diff(row[k], float(r[key]), 1e-5, key)
            checks[method] = ck
            np.savez_compressed(out / (method + "_maps.npz"), draw_indices=ids, z=raw[ids],
                                truth_logk=inp["truth_logk"], truth_head=inp["truth_head"],
                                **map_arrays(km, "lnK"), **map_arrays(hm, "head"))
            rows.append(row)
            print("Verified", cid, method, row["lnK_coverage95"], row["head_coverage95"], flush=True)
        verification[str(cid)] = checks
    table(OUT / "svi_nuts_3case.csv", rows)
    table(OUT / "nuts_diagnostics.csv", diag)
    write_json(OUT / "benchmark.json", dict(results=rows, diagnostics=diag, verification=verification,
               replay_hardware=bench.hardware_info(device), release=relative(SCRIPTS / "run_svi_mcmc_benchmark.py"),
               prior=relative(bench.DEFAULT_INVERSE),
               pi_unet=relative(SOURCE / "checkpoints/mf6_pilot_unet.pt")))


def break_even(fixed, own, alternative):
    """Smallest positive integer n satisfying fixed + n*own < n*alternative."""
    gap = alternative - own
    if gap <= 0:
        return None
    n = max(1, math.floor(fixed / gap) + 1)
    require(n * gap > fixed and (n - 1) * gap <= fixed, "break-even rounding")
    return n


def ledger(benchmark, timing):
    rows = benchmark["results"]
    training = timing["archived_retraining_s"]
    offline = timing["offline_full_s"]
    projected = timing["offline_by_projection_s"]
    reps = {x["case_id"]: x["forward_s"] for x in timing["representative_calls"]}
    allcalls = read_table(OUT / "mf6_all_165.csv")
    results, scenarios, amortized = [], [], []
    for cid in (*CASES, "mean"):
        sub = [r for r in rows if cid == "mean" or r["case_id"] == cid]
        def avg(method, key):
            return float(np.mean([r[key] for r in sub if r["method"] == method]))
        def avgcall(field):
            return float(np.mean([float(r[field]) for r in allcalls if cid == "mean" or
                                  r["scenario"] == CASES[cid]]))
        s, m = (avg(x, "online_s") for x in ("SVI", "NUTS"))
        se, me = (avg(x, "online_surrogate_evals") for x in ("SVI", "NUTS"))
        sp, mp = (avg(x, "full_summary_replay_s") for x in ("SVI", "NUTS"))
        f = timing["mean_three_forward_s"] if cid == "mean" else reps[cid]
        label = dict(case_id=cid, scenario=CASES.get(cid, "equal case mix"))
        rec = dict(**label, single_forward_s=f, all_cases_forward_mean_s=avgcall("forward_s"),
                   training_s=training, full_build_s=offline, projected_build_s=projected,
                   svi_s=s, nuts_s=m, online_speedup=m/s,
                   svi_online_evals=se, nuts_online_evals=me,
                   svi_summary_s=sp, nuts_summary_s=mp, summary_draws_per_method=5000,
                   svi_fit_and_summary_s=s+sp, nuts_fit_and_summary_s=m+mp,
                   speedup_including_summaries=(m+mp)/(s+sp),
                   svi_first_s=offline+s, nuts_first_s=offline+m,
                   svi_first_with_summary_s=offline+s+sp, nuts_first_with_summary_s=offline+m+mp,
                   speedup_first_with_summary=(offline+m+mp)/(offline+s+sp),
                   vs_shared_nuts_n=break_even(0, s, m),
                   vs_nuts_if_only_svi_pays_build_n=break_even(offline, s, m),
                   vs_one_mf6_n=break_even(offline, s, f),
                   vs_equal_svi_calls_n=break_even(offline, s, se*f),
                   vs_equal_svi_calls_projected_build_n=break_even(projected, s, se*f),
                   vs_equal_svi_calls_full_mean_n=break_even(offline, s, se*avgcall("forward_s")),
                   vs_equal_svi_calls_plus_summary_n=break_even(offline, s+sp, (se+5000)*f),
                   min_calls_for_eventual_savings=math.floor(s/f)+1,
                   min_calls_for_first_inversion_savings=math.floor((offline+s)/f)+1)
        results.append(rec)
        for k, desc, full in [(1, "single solve only", False), (50, "50 calls", False),
                              (100, "100 calls", False), (se, "SVI call count", False),
                              (me, "Mean NUTS calls" if cid == "mean" else "NUTS call count", False),
                              (se+5000, "SVI plus predictions", True)]:
            cost = s + (sp if full else 0)
            scenarios.append(dict(**label, interpretation=desc, mf6_calls_per_inversion=k, single_forward_s=f,
                                  direct_mf6_projected_s=k*f, svi_recurring_s=cost,
                                  first_strict_win_n=break_even(offline, cost, k*f),
                                  first_strict_win_using_projected_build_n=break_even(projected, cost, k*f)))
        for n in (1, 2, 3, 5, 10, 20, 50, 100, 500, 1000):
            amortized.append(dict(**label, inversions=n, build_per_inversion_s=offline/n,
                                  svi_per_inversion_s=offline/n+s, nuts_per_inversion_s=offline/n+m,
                                  svi_plus_summary_per_inversion_s=offline/n+s+sp,
                                  nuts_plus_summary_per_inversion_s=offline/n+m+mp,
                                  direct_at_svi_call_count_per_inversion_s=se*f,
                                  speedup_with_build=(offline+n*m)/(offline+n*s)))
    table(OUT / "timing_ledger.csv", results)
    table(OUT / "direct_mf6_break_even.csv", scenarios)
    table(OUT / "amortization.csv", amortized)
    return dict(by_case_and_mean=results, direct_scenarios=scenarios,
                pooled_online_speedup=results[-1]["online_speedup"],
                mean_casewise_speedup=float(np.mean([r["online_speedup"] for r in results[:3]])),
                total_three_svi_online_s=sum(r["svi_s"] for r in results[:3]),
                total_three_nuts_online_s=sum(r["nuts_s"] for r in results[:3]),
                build_once_three_svi_s=offline+sum(r["svi_s"] for r in results[:3]),
                build_once_three_nuts_s=offline+sum(r["nuts_s"] for r in results[:3]),
                formula="For direct MF6 using k forwards per inversion, first n with F+n*S < n*k*t "
                        "is floor(F/(k*t-S))+1 when k*t>S. Otherwise no crossover (null). "
                        "F is one shared full build. t is per-case forward time or three-case mean. "
                        "For surrogate NUTS, F cancels; compare recurring costs directly.",
                scope="Online timers follow the release. Summary times count one matched replay with "
                      "both variable distributions per method, excluding disk output. "
                "The learned inverse prior is already available. No learned-prior retraining, "
                      "case setup, or direct inversion optimizer/gradient costs are included.")


def point_differences(results):
    rows = []
    for cid in CASES:
        s, n = (next(r for r in results if r["case_id"] == cid and r["method"] == name)
                for name in ("SVI", "NUTS"))
        r = dict(case_id=cid, scenario=CASES[cid])
        for v in ("lnK", "head"):
            for k in ("rmse", "r2", "mean_sd", "width95"):
                f = v + "_" + k
                r[f] = s[f] - n[f]
            f = v + "_coverage95"
            r[f+"_pp"] = 100*(s[f]-n[f])
        rows.append(r)
    return rows


def report():
    bench = js(OUT / "benchmark.json")
    table(OUT / "svi_minus_nuts.csv", point_differences(bench["results"]))
    costs = ledger(bench, js(FORWARD))
    write_json(OUT / "timing_ledger.json", costs)
    print("Pooled online speedup:", costs["pooled_online_speedup"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "fit", "time", "replay", "report"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage in ("fit", "all"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        print(sys.version, torch.__version__, torch.cuda.get_device_name(0), flush=True)
        fit(args.resume)
    if args.stage in ("time", "all"):
        time_forward(args.resume)
    if args.stage in ("replay", "all"):
        replay()
    if args.stage in ("report", "all") or (args.stage == "replay" and FORWARD.exists()):
        report()


if __name__ == "__main__":
    main()
