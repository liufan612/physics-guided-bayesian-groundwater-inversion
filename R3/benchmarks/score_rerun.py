"""Score new synthetic benchmark fits without changing the reference grids or tables."""
import argparse
import csv

import numpy as np

from verify import COMMON, FIG, HERE, RESULTS, DATA, EVALUATION, REPRESENTATIVES, metrics, average, read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["kldnn", "vidgp", "picd", "es_mda"])
    method = parser.parse_args().method
    target = HERE / ("exp_kldnn" if method == "kldnn" else "exp_vidgp_picd") / "runs"
    reference = {(r["layout"], int(r["case_id"])): r for r in read_csv(RESULTS / "comparison_by_case.csv")
                 if r["method_id"] == method}
    with np.load(DATA, allow_pickle=False) as data:
        k, h = data["logk"], data["head"]
    rows = []
    for layout, ids in ((COMMON, EVALUATION), (FIG, REPRESENTATIVES)):
        scores = []
        for cid in ids:
            file = f"{layout}_{cid:04d}.npz" if method == "kldnn" else f"{layout}/{method}_{cid:04d}.npz"
            with np.load(target / "fields" / file, allow_pickle=False) as raw:
                if "mf6_head" not in raw:
                    raise ValueError(f"Missing physical head grid for {file}. Complete the MODFLOW stage first.")
                fields = {name: raw[name] for name in ("logk_mean", "head_mean", "mf6_head", "logk_sd") if name in raw}
                rec = metrics(k[cid], h[cid], fields)
                scores.append(rec)
                diffs = {key + "_change": value - float(reference[layout, cid][key])
                         for key, value in rec.items() if value is not None}
                rows.append(dict(layout=layout, case_id=cid, method_id=method, fit_seed=int(raw["fit_seed"]),
                                 seconds=float(raw["seconds"]), **rec, **diffs))
        print(layout, method, average(scores))
    output = target / f"{method}_comparison.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote", output)


if __name__ == "__main__":
    main()
