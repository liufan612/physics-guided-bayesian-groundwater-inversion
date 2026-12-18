"""Recompute Tables 2 and S6 from full precision archived synthetic grids using NumPy."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DATA = HERE.parents[1] / "WR_rebuild/outputs/mf6_highcontrast_physics_surrogate/data/mf6_pilot_dataset.npz"
FIG = "figure8_learned"
COMMON = "common_idw"
REPRESENTATIVES = (50, 105, 160)
EVALUATION = tuple(i + j for i in REPRESENTATIVES for j in range(5))
METHODS = {
    COMMON: ("a1", "a2", "es_mda", "kldnn", "vidgp", "picd"),
    FIG: ("idw", "gp", "es", "pinn", "es_mda", "kldnn", "vidgp", "picd", "learned"),
}
SPREAD = {"a1", "a2", "learned", "es_mda", "kldnn", "vidgp"}
TIMES = ("seconds", "mf6_seconds", "offline_surrogate_s", "offline_vae_s")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def grids(method):
    """Lossless byte shuffle for compression. Each returned stack is (fit, row, column)."""
    if method not in set(METHODS[COMMON] + METHODS[FIG]):
        raise KeyError(method)
    result = {}
    with np.load(RESULTS / f"{method}.npz", allow_pickle=False) as data:
        keys = {"logk_mean", "head_mean", "mf6_head"}
        if method in SPREAD:
            keys.add("logk_sd")
        assert set(data.files) == keys
        for key in data.files:
            planes = data[key]
            dtype = "<f8" if (method, key) == ("picd", "head_mean") else "<f4"
            assert planes.dtype == np.uint8 and planes.shape[0] == np.dtype(dtype).itemsize
            assert planes.shape[2:] == (150, 150)
            raw = np.ascontiguousarray(planes.transpose(1, 2, 3, 0))
            field = raw.view(dtype)[..., 0]
            assert np.isfinite(field).all()
            result[key] = field
    return result


def score(truth, prediction):
    ref = truth.astype(np.float64)
    assert ref.shape == prediction.shape == (150, 150)
    mse = np.mean((ref - prediction) ** 2)
    return np.sqrt(mse), 1 - mse / ref.var()


def metrics(k, h, fields):
    result = {}
    for name, truth, key in (("k", k, "logk_mean"), ("head", h, "head_mean"), ("mf6", h, "mf6_head")):
        result[name + "_rmse"], result[name + "_r2"] = score(truth, fields[key])
    result["head_to_mf6_rmse"] = score(fields["mf6_head"], fields["head_mean"])[0]
    result["k_sd"] = result["coverage95_pct"] = None
    if "logk_sd" in fields:
        sd = fields["logk_sd"].astype(np.float64)
        assert np.all(sd >= 0)
        result["k_sd"] = sd.mean()
        error = np.abs(k.astype(np.float64) - fields["logk_mean"])
        result["coverage95_pct"] = 100 * np.mean(error <= 1.96 * sd)
    return result


def check(record, computed):
    for name, value in computed.items():
        if value is None:
            assert record[name] == "", (record, name)
        else:
            np.testing.assert_allclose(float(record[name]), value, rtol=1e-10, atol=1e-10,
                                       err_msg=f"{record.get('method_id')} {record.get('case_id')} {name}")


def average(rows):
    result = {}
    for key in rows[0]:
        values = [r[key] for r in rows]
        if None in values:
            assert all(x is None for x in values)
            result[key] = None
        else:
            result[key] = float(np.mean(values))
    return result


def check_forward(head):
    folder = HERE / "exp_kldnn"
    rows = read_csv(folder / "forward_15cases.csv")
    assert tuple(int(r["case_id"]) for r in rows) == EVALUATION
    with np.load(folder / "forward_heads.npz", allow_pickle=False) as predictions:
        np.testing.assert_array_equal(predictions["case_id"], EVALUATION)
        for tag in ("kldnn", "unet"):
            stack = predictions[tag]
            for i, cid in enumerate(EVALUATION):
                rmse, r2 = score(head[cid], stack[i])
                check(rows[i], {tag + "_rmse_m": rmse, tag + "_r2": r2})
            print(f"Forward {tag} RMSE (m) {np.mean([float(r[tag+'_rmse_m']) for r in rows]):.6f}")


def main():
    if not __debug__:
        raise RuntimeError("Please run without -O so all checks are active.")
    with np.load(DATA, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["case_id"], np.arange(165))
        np.testing.assert_array_equal(np.flatnonzero(data["split"] == "eval"), EVALUATION)
        k, h = data["logk"], data["head"]
    check_forward(h)
    fits = read_csv(RESULTS / "fits.csv")
    by_case = read_csv(RESULTS / "comparison_by_case.csv")
    means = read_csv(RESULTS / "comparison_means.csv")
    cases = {FIG: REPRESENTATIVES, COMMON: EVALUATION}
    expected = {(layout, method, i) for layout in cases for method in METHODS[layout] for i in cases[layout]}
    assert (len(fits), len(by_case), len(means)) == (177, 117, 15)
    groups = defaultdict(list)
    for method in sorted(set(METHODS[COMMON] + METHODS[FIG])):
        arrays = grids(method)
        rows = [r for r in fits if r["method_id"] == method]
        assert [int(r["index"]) for r in rows] == list(range(len(rows)))
        assert all(len(a) == len(rows) for a in arrays.values())
        for idx, row in enumerate(rows):
            cid = int(row["case_id"])
            fields = {name: a[idx] for name, a in arrays.items()}
            values = metrics(k[cid], h[cid], fields)
            check(row, values)
            values.update({key: float(row[key]) if row[key] else None for key in TIMES})
            if method in ("picd", "kldnn"):
                # The 40-member KL-DNN average introduces float32 summation roundoff.
                np.testing.assert_allclose(fields["head_mean"][:, [0, -1]], h[cid][:, [0, -1]],
                                           rtol=0, atol=2e-6 if method == "kldnn" else 0)
            groups[row["layout"], method, cid].append(values)
    assert set(groups) == expected
    point = {}
    for row in by_case:
        key = row["layout"], row["method_id"], int(row["case_id"])
        assert key not in point
        assert len(groups[key]) == int(row["fits_per_case"]) == (3 if key[1] in ("a1", "a2") else 1)
        point[key] = average(groups[key])
        check(row, point[key])
    assert set(point) == expected
    summary = {}
    for row in means:
        key = layout, method = row["layout"], row["method_id"]
        assert key not in summary and int(row["n_cases"]) == len(cases[layout])
        summary[key] = average([point[layout, method, cid] for cid in cases[layout]])
        check(row, summary[key])
    assert set(summary) == {(layout, method) for layout, method, _ in expected}
    for layout, label in ((COMMON, "Table S6"), (FIG, "Table 2")):
        print(f"\n{label}  mean per-case RMSE")
        print("method         ln K   method head (m)  MF6 head (m)")
        for method in METHODS[layout]:
            r = summary[layout, method]
            print(f"{method:10s} {r['k_rmse']:8.5f}   {r['head_rmse']:11.5f}   {r['mf6_rmse']:11.5f}")
    for method, baseline, metric, count in (
            ("picd", "a1", "k_rmse", 13), ("picd", "a1", "mf6_rmse", 14),
            ("vidgp", "a2", "k_rmse", 9)):
        n = sum(point[COMMON, method, cid][metric] < point[COMMON, baseline, cid][metric]
                for cid in EVALUATION)
        assert n == count
        print(f"{method} lower {metric} than {baseline} in {n}/15 cases")
    for cid in REPRESENTATIVES:
        assert min(METHODS[FIG], key=lambda m: point[FIG, m, cid]["k_rmse"]) == "learned"
    assert min(METHODS[FIG], key=lambda m: summary[FIG, m]["mf6_rmse"]) == "learned"
    print("Verified 177 fits, 117 case rows, 15 layout-method summaries and 15 forward pairs.")


if __name__ == "__main__":
    main()
