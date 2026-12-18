"""Propagate paired guide samples through three frozen U-Nets and MODFLOW 6."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import run_block_b_3case_svi_nuts as block
from run_block_b_3case_svi_nuts import (
    OUT, HERE, ARCH, CASES, SEED, CFG, MF6, SOURCE, arrays, js, relative, write_json,
    read_table, table, score, diff, require, fresh_workspace,
    make_target, summarize, map_arrays)
import numpy as np

VARIANTS = {"data": "UNet_data", "soft": "PI_UNet_PDE_BC", "hard": "PI_UNet_hard_BC"}
CP = {name: HERE / "weights" / (name + ".pt") for name in VARIANTS}
BC = OUT / "hardbc"
SUBSET_SEED = SEED + 576
IDS = np.sort(np.random.default_rng(SUBSET_SEED).choice(512, size=64, replace=False))
NORMALS = np.random.default_rng(SEED+7001).standard_normal((512, 64))


def destination(cid, method=""):
    return BC / f"{CASES[cid]}_{cid}" / method


def checked_inputs(cid, dataset, bench):
    # The published cases share the same basis, including its numerical orientation.
    inp = arrays(ARCH / "figure_source_data/benchmark_inputs.npz")
    if cid != 160:
        inp.update(arrays(HERE / "benchmark" / f"{CASES[cid]}_{cid}" / "inputs.npz"))
    for field, name in [("k", "logk"), ("head", "head")]:
        truth = inp["truth_"+name]
        require(np.array_equal(truth, dataset[name][cid]), "case identity")
        require(np.array_equal(truth[tuple(inp[field+"_points"].T)], inp[field+"_values"]), "observations")
    inp["x_template"] = dataset["x"][cid].astype(np.float32)
    return inp, {"case_id": cid}


def field_draws(inp, z, coeff):
    return (inp["prior_mean"][None] + np.einsum("br,rhw->bhw", z*coeff, inp["basis"])).astype(np.float32)


def estimate(inp, posterior, coeff):
    loc = posterior["loc"].astype(float)
    scale = posterior["scale"].astype(float)
    return (inp["prior_mean"] + np.einsum("r,rhw->hw", loc*coeff, inp["basis"]),
            np.einsum("r,rhw->hw", (scale*coeff)**2, inp["basis"]**2))


def normal_error(folder):
    post = arrays(folder / "posterior_samples_svi.npz")
    params = js(folder / "svi_metrics.json")
    require(params["iterations"] == 500 and params["posterior_latent_samples"] == 512 and
            params["seed"] == SEED and params["learning_rate"] == .035 and
            np.isfinite(params["loss_final"]), f"SVI budget {folder}")
    expected = (post["loc"][None] + post["scale"][None] * NORMALS).astype(np.float32)
    diff(post["z"], expected, 1e-6, "identical base draws")
    return diff((post["z"] - post["loc"]) / post["scale"], NORMALS, 1e-4, "normal pairing")


def predict(target, k):
    import torch
    with torch.inference_mode():
        heads = []
        for start in range(0, len(k), 8):
            v = torch.as_tensor(k[start:start+8], dtype=torch.float32, device=target.device)
            x = target.x_base[None].repeat(len(v), 1, 1, 1)
            x[:, 0] = v
            x = (x - target.x_mean[None, :, None, None]) / target.x_std[None, :, None, None]
            heads.append((target.surrogate(x)[:, 0] * target.head_std + target.head_mean).cpu().numpy())
        return np.concatenate(heads)


def fit_all(dataset, bench, resume):
    import torch
    import pyro
    from run_forward_surrogate_baselines import UNetSmall
    from hard_boundary import HardBCUNet

    torch.set_num_threads(4)
    pyro.enable_validation(True)
    device = torch.device("cuda")
    require(torch.cuda.is_available(), "CUDA required")
    manifest = dict(hardware=bench.hardware_info(device), architecture=relative(HERE/"hard_boundary.py"),
                    selection="Frozen best_combined.pt per variant", checkpoints={}, cases={},
                    inference=dict(draws=512, steps=500, learning_rate=.035, guide="AutoDiagonalNormal",
                                   svi_seed=SEED, normal_seed=SEED+7001, observation_seed=SEED+919,
                                   rank=64, sigma_k=.2, sigma_h=.3, residual_scale=.18),
                    subset_seed=SUBSET_SEED, paired_indices_zero_based=IDS.tolist())
    models = {}
    for method, path in CP.items():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        variant = payload["variant"]["name"]
        require(variant == VARIANTS[method], f"variant mismatch {variant}")
        for key in ("x_mean", "x_std", "head_mean", "head_std"):
            diff(payload["stats"][key], dataset["stats"][key], 1e-7, "normalization " + key)
        if method == "hard":
            model = HardBCUNet(payload["stats"], base=32)
            model.core.load_state_dict(payload["model"], strict=True)
        else:
            model = UNetSmall(base=32)
            model.load_state_dict(payload["model"], strict=True)
        models[method] = (model.to(device).eval().requires_grad_(False), payload["stats"])
        manifest["checkpoints"][method] = dict(path=relative(path), epoch=int(payload["epoch"]),
                                               variant=variant)
    for cid in CASES:
        inp, verified = checked_inputs(cid, dataset, bench)
        for method, (model, stats) in models.items():
            out = destination(cid, method)
            (out / "figure_source_data").mkdir(parents=True, exist_ok=True)
            target = make_target(bench, model, stats, inp, device)
            if not (resume and (out / "posterior_samples_svi.npz").exists() and (out / "svi_metrics.json").exists()):
                print(f"Case {cid}, {method}, 500 steps", flush=True)
                bench.run_svi(target, 500, 512, .035, SEED, out)
            error = normal_error(out)
            verified[method] = dict(max_paired_normal_error=error)
            post = arrays(out / "posterior_samples_svi.npz")
            coeff = target.coefficient_scale.detach().cpu().numpy()
            k = field_draws(inp, post["z"], coeff)
            mu, var = estimate(inp, post, coeff)
            h = predict(target, k)
            h_at_mu = predict(target, mu[None])[0]
            require(h.shape == k.shape == (512, 150, 150) and np.isfinite(h).all(), "paired arrays")
            np.savez_compressed(out / "predictions.npz", coefficient_scale=coeff, mean_logk=mu,
                                variance_logk=var, surrogate_heads=h, surrogate_head_at_mean_logk=h_at_mu)
            print("Verified SVI pairing", cid, method, f"{error:.3g}", flush=True)
        manifest["cases"][str(cid)] = verified
    write_json(BC / "fit_protocol.json", manifest)


def physical_all(dataset, bench, resume):
    """Use net recharge as in the archived matched check, only after verifying truth."""
    import run_mf6_pilot_experiments as pilot
    require(MF6.is_file(), "Set MF6_EXE or put mf6 on PATH")
    cfg = pilot.Config(**js(CFG))
    solver = fresh_workspace(OUT / "tmp", "hardbc")
    for cid in CASES:
        inp, _ = checked_inputs(cid, dataset, bench)
        x = inp["x_template"]
        require(np.allclose(x[3, :, -1], cfg.right_head), "right head")
        def run(k, ident):
            path = solver / str(cid) / ident
            require(path.resolve().is_relative_to(solver) and not path.exists(), "fresh MF6 path")
            h = pilot.run_mf6_case(k.astype(np.float32), x[2, :, 0], x[1], [], cfg, MF6, path)
            require(np.isfinite(h).all() and np.max(np.abs(h)) < 1e10, "MF6 head")
            return h
        truth_replay = run(inp["truth_logk"], "truth")
        truth_error = score(inp["truth_head"], truth_replay)[0]
        require(truth_error < 1e-3, f"case {cid} net-source replay {truth_error} m")
        np.savez_compressed(destination(cid)/"truth_replay.npz", head=truth_replay)
        print("Truth replay RMSE (m)", cid, truth_error, flush=True)
        for method in VARIANTS:
            out = destination(cid, method)
            dest = out / "physical.npz"
            if resume and dest.exists():
                test = arrays(dest)
                if (np.array_equal(test["ids"], IDS if cid != 160 else np.arange(512)) and
                    np.array_equal(test["z"], arrays(out/"posterior_samples_svi.npz")["z"])):
                    print("Reusing physical results", cid, method, flush=True)
                    continue
            start = time.perf_counter()
            est = arrays(out / "predictions.npz")
            post = arrays(out / "posterior_samples_svi.npz")
            at_mean = run(est["mean_logk"], f"{method}/mean_logk")
            ids = IDS if cid != 160 else np.arange(512)
            heads = np.empty((len(ids), 150, 150), dtype=np.float32)
            if len(ids):
                k = field_draws(inp, post["z"][ids], est["coefficient_scale"])
                for j, ix in enumerate(ids):
                    heads[j] = run(k[j], f"{method}/draw_{ix:04d}")
                    if (j+1) % 16 == 0:
                        print(cid, method, f"MF6 draws {j+1}/{len(ids)}", flush=True)
            np.savez_compressed(dest, ids=ids, z=post["z"], physical_heads=heads, physical_head_at_mean_logk=at_mean,
                                workspace=relative(solver / str(cid)), elapsed_s=time.perf_counter()-start)
            print(cid, method, "MF6 at mean RMSE (m)", score(inp["truth_head"], at_mean)[0], flush=True)


def maps(draws):
    require(draws.shape[1:] == (150, 150) and np.isfinite(draws).all(), "field draw shape")
    lo, hi = np.quantile(draws, [.025, .975], axis=0, method="linear")
    return np.stack((draws.mean(axis=0, dtype=float), draws.std(axis=0, dtype=float), lo, hi))


def interior_coverage(truth, fields):
    lo, hi = fields[2:]
    return float(((lo <= truth) & (truth <= hi))[:, 1:-1].mean())


def accuracy(inp, kdraw, hs, mu, h_at_mu, hf_at_mu, method):
    tk, th = inp["truth_logk"], inp["truth_head"]
    km, hm = maps(kdraw), maps(hs)
    lnkr, lnkr2 = score(tk, mu)
    physr, physr2 = score(th, hf_at_mu)
    target_cols = np.stack([inp["x_template"][2, :, 0], inp["x_template"][3, :, -1]], axis=-1)
    boundary_error = hs[:, :, [0, -1]].astype(float) - target_cols
    max_abs = float(np.abs(boundary_error).max())
    if method == "hard":
        require(max_abs < 1e-5, "hard-BC columns not imposed")
    info = dict(mean_lnK_rmse=lnkr, mean_lnK_r2=lnkr2,
                mf6_at_mean_lnK_rmse_m=physr, mf6_at_mean_lnK_r2=physr2,
                surrogate_at_mean_lnK_rmse_m=score(th, h_at_mu)[0],
                chd_max_abs_m=max_abs, chd_rmse_m=float(np.sqrt((boundary_error**2).mean())),
                head_interior_coverage95=interior_coverage(th, hm),
                **summarize(tk, km, "lnK"), **summarize(th, hm, "head"))
    return info, {**map_arrays(km, "lnK"), **map_arrays(hm, "head")}


def rms_by_draw(a, b):
    return np.sqrt(np.mean(np.square(a.astype(float)-b), axis=(1, 2)))


def physical_summary(truth, hs, hf):
    discrepancy = rms_by_draw(hs, hf)
    error = rms_by_draw(hf, truth)
    fm = maps(hf)
    return dict(mf6_draws=len(hf), discrepancy_mean_m=float(discrepancy.mean()),
                discrepancy_median_m=float(np.median(discrepancy)),
                discrepancy_sd_m=float(discrepancy.std()),
                discrepancy_interior_m=float(rms_by_draw(hs[:, :, 1:-1], hf[:, :, 1:-1]).mean()),
                mf6_draw_rmse_mean_m=float(error.mean()),
                mf6_interior_coverage95=interior_coverage(truth, fm),
                **summarize(truth, fm, "mf6_head")), discrepancy, error, fm


def paired_changes(rows):
    pairs = []
    keys = ("mean_lnK_rmse", "mean_lnK_r2", "mf6_at_mean_lnK_rmse_m", "mf6_at_mean_lnK_r2",
            "surrogate_at_mean_lnK_rmse_m", "head_rmse", "head_r2",
            "discrepancy_mean_m", "discrepancy_interior_m", "mf6_draw_rmse_mean_m",
            "mf6_head_rmse", "chd_rmse_m", "lnK_width95", "head_width95", "mf6_head_width95")
    rates = ("lnK_coverage95", "head_coverage95", "head_interior_coverage95", "mf6_head_coverage95",
             "mf6_interior_coverage95")
    for cid in CASES:
        data = {r["method"]: r for r in rows if r["case_id"] == cid}
        for right, left in (("hard", "soft"), ("hard", "data"), ("soft", "data")):
            pairs.append(dict(case_id=cid, scenario=CASES[cid], contrast=right+" minus "+left,
                              **{k: data[right][k] - data[left][k] for k in keys},
                              **{k + "_pp": 100*(data[right][k] - data[left][k]) for k in rates}))
    return pairs


def results(dataset, bench):
    manifest = js(BC / "fit_protocol.json")
    rows, per_draw, balanced = [], [], []
    replay = {}
    for cid, scenario in CASES.items():
        inp, _ = checked_inputs(cid, dataset, bench)
        th = inp["truth_head"]
        replay[str(cid)] = score(th, arrays(destination(cid)/"truth_replay.npz")["head"])[0]
        require(replay[str(cid)] < 1e-3, "truth replay")
        for method in VARIANTS:
            out = destination(cid, method)
            label = dict(case_id=cid, scenario=scenario, method=method)
            post = arrays(out / "posterior_samples_svi.npz")
            est = arrays(out / "predictions.npz")
            phys = arrays(out / "physical.npz")
            normal_error(out)
            require(np.array_equal(post["z"], phys["z"]), "physical fit identity")
            k = field_draws(inp, post["z"], est["coefficient_scale"])
            mu, var = estimate(inp, post, est["coefficient_scale"])
            diff(mu, est["mean_logk"], 1e-8, "exact mean ln K")
            diff(var, est["variance_logk"], 1e-8, "exact variance ln K")
            fresh, mapset = accuracy(inp, k, est["surrogate_heads"], mu, est["surrogate_head_at_mean_logk"],
                                     phys["physical_head_at_mean_logk"], method)
            ids = phys["ids"]
            require(np.array_equal(ids, IDS if cid != 160 else np.arange(512)), "paired draw selection")
            hs, hf = est["surrogate_heads"][ids], phys["physical_heads"]
            source = relative(out / "physical.npz")
            require(hs.shape == hf.shape == (len(ids), 150, 150) and np.isfinite(hf).all(), "MF6 pairing")
            stats, d, e, fm = physical_summary(th, hs, hf)
            selected = np.isin(ids, IDS)
            require(np.array_equal(ids[selected], IDS), "matched subset")
            same64 = physical_summary(th, hs[selected], hf[selected])[0] if cid == 160 else stats
            balanced.append(dict(**label, **same64))
            for j, idx in enumerate(ids):
                per_draw.append(dict(**label, draw=int(idx), common64=bool(selected[j]),
                                     source="fresh",
                                     surrogate_mf6_rmse_m=float(d[j]), mf6_truth_rmse_m=float(e[j])))
            np.savez_compressed(out / "summaries.npz", **mapset, **map_arrays(fm, "mf6_head"),
                                mf6_ids=ids, common64_ids=IDS)
            run = js(out / "svi_metrics.json")
            row = dict(**label, svi_draws=512, svi_steps=run["iterations"],
                       svi_s=run["inference_wall_seconds"], svi_evals=run["pi_unet_inference_evaluations"],
                       **fresh, **stats, discrepancy_common64_m=same64["discrepancy_mean_m"],
                       mf6_coverage95_common64=same64["mf6_head_coverage95"],
                       mf6_source=source, solver_workspace=str(phys["workspace"].item()))
            rows.append(row)
            print("Paired check", cid, method, "lnK/MF6/discrepancy", row["mean_lnK_rmse"],
                  row["mf6_at_mean_lnK_rmse_m"], row["discrepancy_mean_m"], flush=True)
    require(len(rows) == 9 and len(per_draw) == 1920, "incomplete paired comparison")
    changes = paired_changes(rows)
    contrasts = [r for r in changes if r["contrast"] == "hard minus soft"]
    counts = {key: sum(r[key] < 0 for r in contrasts) for key in
              ("mean_lnK_rmse", "head_rmse", "mf6_at_mean_lnK_rmse_m", "discrepancy_mean_m",
               "mf6_draw_rmse_mean_m", "chd_rmse_m")}
    counts["discrepancy_common64_m"] = sum(
        next(r for r in balanced if r["method"] == "hard" and r["case_id"] == c)["discrepancy_mean_m"] <
        next(r for r in balanced if r["method"] == "soft" and r["case_id"] == c)["discrepancy_mean_m"]
        for c in CASES)
    table(OUT / "hardbc_3case.csv", rows)
    table(OUT / "hardbc_paired_differences.csv", changes)
    table(OUT / "hardbc_per_draw.csv", per_draw)
    table(OUT / "hardbc_common64.csv", balanced)
    report = dict(protocol=manifest, fresh_truth_replay_rmse_m=replay, results=rows,
                  differences=changes, matched64=balanced, total_mf6_draws=1920,
                  fresh_mean_field_runs=9, fresh_truth_runs=3,
                  definitions="All SVI summary fields and head at E[ln K] use fresh paired fits. "
                  "mean_lnK_rmse uses analytic guide mean; lnK_rmse uses the empirical 512-draw mean. "
                  "head_rmse scores mean predicted head. mf6_head_rmse scores ensemble mean MF6 head. "
                  "discrepancy_mean_m averages within-draw surrogate vs MF6 spatial RMSE.")
    write_json(OUT / "hardbc.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "fit", "physical", "report"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    import run_svi_mcmc_benchmark as bench
    dataset = bench.load_dataset_from_dir(SOURCE)
    if args.stage in ("all", "fit"):
        fit_all(dataset, bench, args.resume)
    if args.stage in ("all", "physical"):
        physical_all(dataset, bench, args.resume)
    if args.stage in ("all", "report"):
        results(dataset, bench)
        if (OUT / "benchmark.json").exists() and block.FORWARD.exists():
            block.report()


if __name__ == "__main__":
    main()
