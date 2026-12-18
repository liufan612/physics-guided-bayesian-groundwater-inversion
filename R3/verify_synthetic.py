"""Check archived synthetic observations, fit-level results, and optional posterior fields."""
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent
AC = R / "exp_ac"
NK = R / "exp_nk"
VC = R / "verification_controls"
DG = R / "diagnostics"
SEEDS = (20260927, 20260928, 20260929)
CASES = json.loads((AC / "block_a_protocol.json").read_text(encoding="utf8"))["cases"]
METRICS = ("k_rmse", "k_r2", "head_rmse", "head_r2", "k_sd", "coverage95", "width95", "qcoverage95", "qwidth95")


def table(path, count=None):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        data = list(csv.DictReader(fp))
    if count is not None:
        assert len(data) == count, (path, len(data), count)
    return data


def check(x, y, tol=1e-9):
    np.testing.assert_allclose(np.asarray(x, float), np.asarray(y, float), atol=tol, rtol=0, equal_nan=False)


def select(rows, **filters):
    return [a for a in rows if all(a[k] == str(v) for k, v in filters.items())]


def avg(rows, key):
    assert rows, key
    return np.mean([float(a[key]) for a in rows])


def inputs():
    path = R.parent / "WR_rebuild/outputs/mf6_highcontrast_physics_surrogate/data/mf6_pilot_dataset.npz"
    with np.load(path) as raw:
        check(np.where(raw["split"] == "eval")[0], CASES)
        k, h, x = raw["logk"], raw["head"], raw["x"]
    obs = table(NK / "nk_observations.csv", 7965)
    for c in CASES:
        name = f"input_{c:04d}.npz"
        with np.load(AC / "block_a_inputs" / name) as u:
            source = dict(u)
        layouts = [NK / "nk_inputs", AC / "block_c_inputs/common_idw"]
        if c in (50, 105, 160):
            layouts.append(AC / "block_c_inputs/figure8_learned")
        for folder in [AC / "block_a_inputs"] + layouts:
            with np.load(folder / name) as z:
                check(z["case_id"], c)
                check(z["true"], k[c])
                check(z["head_true"], h[c])
                check(z["x_other"], x[c, 1:])
                for stream, grid in (("k", k[c]), ("head", h[c])):
                    pts = z[stream + "_points"]
                    assert np.all((pts >= 0) & (pts < 150))
                    assert len(set(map(tuple, pts))) == len(pts)
                    values = z[stream + "_values"]
                    check(grid[tuple(pts.T)], values)
                    if folder.name != "figure8_learned":
                        check(pts, source[stream + "_points"][:len(pts)])
                    if folder.name == "nk_inputs":
                        rows = select(obs, case_id=c, stream=stream)
                        check([a["order_1based"] for a in rows], np.arange(len(pts)) + 1)
                        check([[a["row_0based"], a["col_0based"]] for a in rows], pts)
                        check([a["value"] for a in rows], values)
                        for n in ([40, 100, 231] if stream == "k" else [300]):
                            check([a[f"used_{stream[0]}{n}"] for a in rows], np.arange(len(pts)) < n)
                if folder.name == "nk_inputs":
                    check(z["idw_231"], source["idw"])
    print("Passed: synthetic truth, layouts and 7,965 observation records")


def get_fields(folder, name, fits, directory):
    path = directory / f"{name}_fields.zip"
    with zipfile.ZipFile(path) as archive:
        keys = [f"R3/{folder.name}/" + row["fields"] for row in fits]
        assert len(archive.namelist()) == len(keys) and set(archive.namelist()) == set(keys)
        for row, key in zip(fits, keys):
            with np.load(io.BytesIO(archive.read(key))) as z:
                yield row, z


def fields(folder, name, fits, directory):
    for row, z in get_fields(folder, name, fits, directory):
        cid = int(row["case_id"])
        check(z["case_id"], cid)
        check(z["fit_seed"], row["fit_seed"])
        with np.load(AC / f"block_a_inputs/input_{cid:04d}.npz") as u:
            k, h = u["true"].astype(float), u["head_true"].astype(float)
        m, sd, lo, hi = [z[key].astype(float) for key in ("logk_mean", "logk_sd", "q025", "q975")]
        assert (sd >= 0).all() and (lo <= hi).all() and (z["head_sd"] >= 0).all()
        for key, truth, est in (("k", k, m), ("head", h, z["head_mean"])):
            mse = np.mean((truth - est) ** 2)
            check(row[key + "_rmse"], np.sqrt(mse))
            check(row[key + "_r2"], 1 - mse / truth.var())
        check(row["hits95"], (np.abs(k - m) <= 1.96 * sd).sum())
        check(row["qhits95"], ((lo <= k) & (k <= hi)).sum())
        check([row["width95"], row["qwidth95"], row["k_sd"]], [3.92 * sd.mean(), (hi - lo).mean(), sd.mean()])
        subset = DG / "subset" / Path(row["fields"]).name
        if subset.is_file():
            with np.load(subset) as compact:
                for key in compact.files:
                    np.testing.assert_array_equal(compact[key], z[key])
    print("Passed:", name, len(fits), "full posterior files incl. Gaussian and empirical hits")


def fit_table(folder, name, count, directory):
    fits = table(folder / f"{name}_fits.csv", count)
    assert len({a["fields"] for a in fits}) == count
    for a in fits:
        assert int(a["cells"]) == 22500 and int(a["case_id"]) in CASES
        for prefix in ("", "q"):
            hits = int(a[prefix + "hits95"])
            assert 0 <= hits <= 22500
            check(a[prefix + "coverage95"], hits / 22500)
    if directory:
        fields(folder, name, fits, directory)
    return fits


def group_tables(a, c):
    # The central A1 setting appears once more in A3, without training new fits.
    centre = [dict(x, block="A3") for x in select(a, block="A1", method="joint", n_head_obs=300)
              if int(x["case_id"]) in (50, 105, 160)]
    assert len(centre) == 9
    for name, source, keys, count in (
        ("block_a", a + centre, ["block", "setting", "method", "n_head_obs"], 80),
        ("block_c", c, ["layout", "method"], 20),
    ):
        groups = table(AC / (name + "_groups.csv"), count)
        if name == "block_a":
            for label in ("A1", "A2", "A3"):
                assert select(groups, block=label) == table(AC / ("block_" + label.lower() + "_groups.csv"))
        for g in groups:
            filters = {k: g[k] for k in keys}
            if g["scenario"] != "pooled":
                filters["scenario"] = g["scenario"]
            chosen = select(source, **filters)
            assert len(chosen) == int(g["n_cases"]) * int(g.get("n_seeds", 1))
            for k in METRICS + ("seconds",):
                check(g[k], avg(chosen, k))
                if name == "block_a":
                    check(g[k + "_seed_sd"], np.std([avg(select(chosen, seed=s), k) for s in SEEDS], ddof=1))
            if g.get("head_rmse_reduction_pct"):
                zero = select(source, **dict(filters, n_head_obs=0))
                stats = [changes(select(zero, seed=s), select(chosen, seed=s)) for s in SEEDS]
                check([g["head_rmse_reduction_pct"], g["head_mse_skill"]], np.mean(stats, axis=0)[1:])
    print("Passed: 531 distinct A fits, 51 C fits and 100 pooled/scenario groups")


def changes(a, b):
    assert sorted(x["case_id"] for x in a) == sorted(x["case_id"] for x in b)
    def mse(group):
        return np.mean([float(x["head_rmse"]) ** 2 for x in group])
    return [100 * (1 - avg(b, k) / avg(a, k)) for k in ("k_rmse", "head_rmse")] + [1 - mse(b) / mse(a)]


def density(folder, fits):
    keys = ("k_rmse_reduction_pct", "head_rmse_reduction_pct", "head_mse_skill")
    for g in table(folder / "nk_sensitivity_table.csv", 24):
        rows = select(fits, rho=g["rho"], n_k_obs=g["n_k_obs"])
        if g["scenario"] != "pooled":
            rows = select(rows, scenario=g["scenario"])
        assert len(rows) == 6 * int(g["n_cases"])
        a, b = [select(rows, n_head_obs=n) for n in (0, 300)]
        stats = [changes(select(a, seed=s), select(b, seed=s)) for s in SEEDS]
        check([g[k] for k in keys], np.mean(stats, axis=0))
        check([g[k + "_seed_sd"] for k in keys], np.std(stats, axis=0, ddof=1))
        for n, part in ((0, a), (300, b)):
            for k in ("k_rmse", "head_rmse", "k_r2", "head_r2", "k_sd", "coverage95_pct", "qcoverage95_pct"):
                check(g[f"{k}_{n}"], avg(part, k))
        if g["scenario"] == "pooled" and g["n_k_obs"] == "40" and g["rho"] == "1.0":
            check(g[keys[0]], -11.44 if folder == NK else 1.78, 0.005)
    print("Passed:", folder.name, "540 fits and 24 density rows")


def controls():
    d = VC / "c1_svi_nuts"
    records = table(d / "benchmark.csv", 6)
    for row in records:
        with np.load(d / row["case_id"] / (row["method"] + "_maps.npz")) as z:
            for key, truth in (("lnK", "truth_logk"), ("head", "truth_head")):
                check(row[key + "_rmse"], np.sqrt(np.mean((z[key + "_mean"].astype(float) - z[truth]) ** 2)), 1e-6)
            p = z["head_disc_cdf_at_truth"]
            check(row["head_disc_equal_tail95"], ((p >= 0.025) & (p <= 0.975)).mean())
    nuts = select(records, method="NUTS")
    check(avg(nuts, "online_s") / avg(select(records, method="SVI"), "online_s"), 156.3, 0.05)
    check([100 * float(x["head_disc_equal_tail95"]) for x in nuts], [81.62, 80.13, 96.50], 0.005)
    d = VC / "c2_modern_baselines"
    cases = table(d / "by_case.csv", 180)
    for g in table(d / "table_s6.csv", 48):
        rows = select(cases, version=g["version"], method_id=g["method_id"])
        if g["scenario"] != "pooled":
            rows = select(rows, scenario=g["scenario"])
        assert len(rows) == int(g["cases"])
        for key in ("k_rmse", "head_rmse", "mf6_rmse"):
            check(g[key], avg(rows, key))
    outlier = select(table(d / "physical_outliers.csv", 6), case_id=54, method_id="a2_rho100")
    assert len(outlier) == 3
    check(avg(outlier, "mf6_rmse"), 67.85, 0.005)
    check(avg(outlier, "head_rmse"), 0.586, 0.0005)
    print("Passed: separate discrepancy controls, 156.3-fold online ratio and case 54")


def diagnostics(a):
    base = table(DG / "density_mf6_135.csv", 135)
    paired = table(DG / "paired_replay_135.csv", 135)
    for row in base:
        fit, = select(a, block="A1", method="joint", case_id=row["case"], seed=row["seed"], n_head_obs=row["n_heads"])
        check(row["unet_rmse"], fit["head_rmse"])
        check(row["logk_rmse"], fit["k_rmse"])
    for row in table(DG / "summary.csv"):
        k = row["metric"]
        all_rows = base if k in base[0] else paired
        actual = avg(select(all_rows, n_heads=row["n_heads"]), k)
        check(row["mean_rmse"], actual)
        check(row["pct_drop_vs_zero"], 100 * (1 - actual / avg(select(all_rows, n_heads=0), k)))
    print("Passed: separate point and matched-draw diagnostics")


def forward_benchmark():
    legacy = AC / "legacy"
    cases = select(table(legacy / "case_metrics.csv", 270), checkpoint="combined")
    groups = table(legacy / "forward_surrogate_4method_scenario_summary.csv", 12)
    names = {"CNN": "CNN", "Encoder-Decoder": "EncoderDecoder", "U-Net": "UNet_data", "PI-U-Net": "UNet_PDE"}
    for row in groups + table(legacy / "forward_surrogate_4method_summary.csv", 4):
        part = select(cases, variant=names[row["method"]])
        if "scenario" in row:
            part = select(part, scenario=row["scenario"])
        assert len(part) == int(row["n"])
        for key in ("head_rmse", "head_r2", "pde_residual", "bc_loss"):
            check(row[key + "_mean"], avg(part, key))
    for scenario, factor in zip(("smooth", "mixed", "stripe"), (89, 48, 56)):
        scores = {r["method"]: float(r["pde_residual_mean"]) for r in select(groups, scenario=scenario)}
        assert round(scores["U-Net"] / scores["PI-U-Net"]) == factor
    print("Passed: separate four-method forward benchmark and residual ratios")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Folder with the three synthetic posterior release ZIPs")
    args = parser.parse_args()
    inputs()
    forward_benchmark()
    a = fit_table(AC, "block_a", 531, args.archives)
    c = fit_table(AC, "block_c", 51, args.archives)
    group_tables(a, c)
    density(NK, fit_table(NK, "nk", 540, args.archives))
    other = VC / "c3_sensitivity_and_nk"
    density(other, table(other / "nk_fits.csv", 540))
    controls()
    diagnostics(a)


if __name__ == "__main__":
    main()
