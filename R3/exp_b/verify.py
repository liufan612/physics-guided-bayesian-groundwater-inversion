"""Check the compact 3-case release with NumPy. No model loading or solver."""
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parents[1] / 'WR_rebuild/results/svi_mcmc_benchmark'
CASES = {50: 'smooth_50', 105: 'mixed_105', 160: 'stripe_160'}


def rows(name):
    with (HERE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(x, y, atol=1e-8):
    np.testing.assert_allclose(float(x), float(y), rtol=0, atol=atol)


def get(table, cid, method=None):
    data = [r for r in table if r["case_id"] == str(cid) and (not method or r["method"] == method)]
    if len(data) != 1:
        raise ValueError((cid, method, len(data)))
    return data[0]


def check_maps(r, a, truth, name):
    mu, sd, lo, hi = [a[name + "_" + key] for key in ["mean", "sd", "q025", "q975"]]
    assert truth.shape == mu.shape == (150, 150) and (sd >= 0).all() and (lo <= hi).all()
    err = mu.astype(float) - truth
    close(np.mean(err**2)**.5, r[name+"_rmse"], 1e-6)
    close(1-np.mean(err**2)/truth.astype(float).var(), r[name+"_r2"], 1e-6)
    close(((lo <= truth) & (truth <= hi)).mean(), r[name+"_coverage95"])
    close((hi-lo).mean(), r[name+"_width95"], 1e-6)
    close(sd.mean(), r[name+"_mean_sd"], 1e-6)


def main():
    assert __debug__, "Run without -O"
    case_rows = rows('svi_nuts_3case')
    diagnostics = rows("nuts_diagnostics")
    hard = rows("hardbc_3case")
    draws = rows("hardbc_per_draw")
    assert len(draws) == 1920 and len(case_rows) == 6 and len(hard) == 9
    common = np.sort(np.random.default_rng(20260625 + 576).choice(512, 64, replace=False))
    with np.load(LEGACY / "figure_source_data/benchmark_inputs.npz") as f:
        shared = dict(f)
    B = shared['basis'].reshape(64, -1).astype(float)
    ev = shared["eigenvalues"].astype(float)
    scale = .18*np.sqrt(ev/ev.sum())
    for cid, label in CASES.items():
        root = HERE / "benchmark" / label
        fit = LEGACY if cid == 160 else root
        cfg = json.loads((fit / "benchmark_config.json").read_text())
        assert cfg["svi_target_checksum"] == cfg["mcmc_target_checksum"] and cfg['target']['case_id'] == cid
        inp = dict(np.load(root / "inputs.npz")) if cid != 160 else shared
        k, h = inp["truth_logk"], inp["truth_head"]
        for key, truth in [('k', k), ('head', h)]:
            np.testing.assert_array_equal(truth[tuple(inp[key+'_points'].T)], inp[key+'_values'])
        rng = np.random.default_rng(20260625 + 9117)
        for key, method in [("svi","SVI"), ("mcmc","NUTS")]:
            z = np.load(fit / ("posterior_samples_"+key+".npz"))["z"]
            assert z.shape == ((5000,64) if key=="svi" else (4,2000,64))
            a = dict(np.load(root / (method+"_maps.npz")))
            ids = rng.choice(z.size//64, 5000, replace=False)
            np.testing.assert_array_equal(ids, a['draw_indices'])
            row = get(case_rows, cid, method)
            check_maps(row, a, k, "lnK")
            check_maps(row, a, h, "head")
            latent = z.reshape(-1, 64)[ids].astype(float)
            pred = inp["prior_mean"].ravel() + (latent.mean(0)*scale) @ B
            np.testing.assert_allclose(pred, a["lnK_mean"].ravel(), rtol=0, atol=2e-6)
        diag = get(diagnostics,cid)
        with np.load(root / 'nuts_diagnostics.npz') as f:
            close(diag['min_ess'], f['ess'].min())
            close(diag['max_rhat'], f['split_rhat'].max())
            corr = np.corrcoef(z.reshape(-1,64),rowvar=False)
            np.testing.assert_allclose(corr, f['correlation'], atol=1e-7)
            close(np.abs(corr[np.triu_indices(64,1)]).max(),diag['max_abs_latent_corr'])
        for method in ['data','soft','hard']:
            base = HERE / 'hardbc' / label / method
            row = get(hard, cid, method)
            a = dict(np.load(base / 'summaries.npz'))
            for name,truth in [('lnK',k),('head',h),('mf6_head',h)]:
                check_maps(row,a,truth,name)
            with np.load(base / "guide.npz") as guide:
                close(np.mean((guide['head_at_mean'].astype(float)-h)**2)**.5,row["mf6_at_mean_lnK_rmse_m"])
                mu = inp['prior_mean'].ravel() + (guide['loc']*scale) @ B
                close(np.mean((mu-k.ravel())**2)**.5,row["mean_lnK_rmse"], 1e-6)
                assert guide["z"].shape == (512,64)
                if cid==160:
                    assert guide["physical_z"].shape == (512,64)
            sub=[r for r in draws if int(r['case_id'])==cid and r['method']==method]
            ids = np.array([int(r['draw']) for r in sub])
            np.testing.assert_array_equal(ids,a['mf6_ids'])
            np.testing.assert_array_equal(ids[np.isin(ids,common)],common)
            discrepancy = np.array([float(r['surrogate_mf6_rmse_m']) for r in sub])
            close(discrepancy.mean(),row['discrepancy_mean_m'])
            close(discrepancy[np.isin(ids,common)].mean(),row['discrepancy_common64_m'])
        print(f"Case {cid} passed. SVI and NUTS verified against saved maps, {3*len(ids)} paired solver draws.")
    calls = rows('mf6_all_165')
    timing = json.loads((HERE / 'mf6_timing.json').read_text())
    assert [int(r['case_id']) for r in calls] == list(range(165))
    close(sum(float(r['forward_s']) for r in calls),timing['measured_165_forward_sum_s'])
    costs=get(rows('timing_ledger'),'mean')
    close(timing['measured_generation_total_s']+timing['archived_retraining_s'], costs['full_build_s'])
    for extra,key in [(False,'online_speedup'),(True,'speedup_including_summaries')]:
        svi,nuts=[sum(float(r["online_s"])+extra*float(r["full_summary_replay_s"]) for r in case_rows
                      if r['method']==m) for m in ("SVI","NUTS")]
        close(nuts/svi,costs[key])
    print("Verified 165 forward timings, pooled speedup %.1fx and forward build %.2f s." %
          (float(costs['online_speedup']),float(costs['full_build_s'])))


if __name__ == "__main__":
    main()
