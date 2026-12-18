"""Recompute the synthetic part of Table S9 from the distributed results."""
from pathlib import Path
from collections import defaultdict
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
PHYS = ROOT / "test1_physics_surrogate"
DISC = ROOT / "test2_discrepancy_likelihood"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def close(x, y, tol=1e-9):
    np.testing.assert_allclose(float(x), float(y), rtol=0, atol=tol)


def avg(data, key):
    return np.mean([float(r[key]) for r in data])


def check_schedule():
    runs = read(PHYS / "forward.json")["runs"]
    for run in runs:
        name = run["name"]
        history = rows(PHYS / name / "history.csv")
        assert [int(r["epoch"]) for r in history] == list(range(1, 221))
        for r in history:
            t = np.clip((int(r["epoch"])-20)/80,0,1)
            close(r["factor"],1 if name=="joint_from_ep1" else .5-.5*np.cos(np.pi*t))
            close(r["composite"],float(r["eval_rmse"])+.0005*float(r["eval_pde"])+.2*float(r["eval_bc"]))
        best = min(history[100:], key=lambda r: float(r["composite"]))
        for k in ("epoch", "eval_rmse", "eval_pde","composite"):
            close(best[k], run["composite"][k])
    assert min(runs[:2],key=lambda r:r["composite"]["composite"]) == read(PHYS / "selection.json")
    selected = read(PHYS / "selection.json")["composite"]
    assert selected["epoch"] == 178
    print("Selected epoch %d, RMSE %.4f m, scaled PDE %.2f." %
          (selected["epoch"],selected["eval_rmse"],selected["eval_pde"]))


def check_fits():
    data = defaultdict(list)
    files = set()
    for root in (PHYS,DISC):
        for fn in root.glob("*_d??/fits.csv"):
            for r in rows(fn):
                n, cid, seed = map(int, (r["heads"],r["case"],r["seed"]))
                disc = float(r["sigma_disc"])
                close(r["sigma_eff"], np.hypot(.30, disc))
                assert int(r["fit_seed"]) == seed+cid*37+n
                assert int(r["reused_zero"]) == int(n==0 and disc>0)
                for prefix in ("", "q"):
                    close(r[prefix+"coverage95"], int(r[prefix+"hits95"])/22500)
                data[r["model"],disc,n].append(r)
                files.add(r["file"])
    assert len(files)==765 and len(data)==21
    groups = rows(DISC / "groups.csv")
    assert len(groups)==21
    for g in groups:
        model,disc,n = g["model"],float(g["sigma_disc"]),int(g["heads"])
        rr = data[model,disc,n]
        assert len(rr)==45 and len({(r["case"],r["seed"]) for r in rr})==45
        for key in ["k_rmse","head_rmse","coverage95","head_cov_disc","head_cov_base","head_cov_obs","k_sd"]:
            close(avg(rr,key),g[key])
        if model in ("epoch96","dynamic_ramp") and n==900 and disc in [0,.48]:
            print("%s, discrepancy %.2f m, 900 heads: ln K RMSE %.4f, head coverage %.2f%%." %
                  (model,disc,float(g["k_rmse"]),100*float(g["head_cov_disc"])))
    for n in (300,900):
        archived = data["epoch96",0,n]
        with np.load(DISC / f"posthoc_{n}.npz") as p:
            err=np.abs(p["head_error"].astype(float))
            sd=p["head_sd"].astype(float)
            assert err.shape==sd.shape==(45,150,150)
            assert sorted(p["fit_seed"]) == sorted(int(r["fit_seed"]) for r in archived)
            before=(err<=1.96*sd).mean()
            after=(err<=1.96*np.hypot(sd,.48)).mean()
            close(100*before,{300:10.97,900:11.55}[n],.005)
            close(100*after,{300:93.20,900:94.54}[n],.005)
            print("Post-hoc only, %d heads: %.2f%% to %.2f%%." % (n,100*before,100*after))


def check_replays():
    ids = sorted(read(DISC / "protocol.json")["mf6_draw_indices"])
    assert len(set(ids))==64
    np.testing.assert_array_equal(ids,sorted(np.random.default_rng(20260625+576).choice(200,64,replace=False)))
    results = {}
    for root,count in [(PHYS,81),(DISC,72)]:
        base=root/"mf6"
        assert max(max(v.values()) for v in read(base/"truth_checks.json").values())<.001
        group=defaultdict(list)
        key=lambda r: (r["model"],r["case"],r["heads"],r["seed"])
        for r in rows(base/"draws.csv"):
            group[key(r)].append(r)
        assert len(group)==count
        fits=rows(base/"fits.csv")
        assert len(fits)==count
        for r in fits:
            dd = group[key(r)]
            assert sorted(int(x["draw"]) for x in dd)==ids
            close(avg(dd,"discrepancy_m"),r["disc_rmse"])
            close(avg(dd,"mf6_error_m"),r["mf6_draw_rmse"])
        for r in rows(base/"summary.csv"):
            rr=[x for x in fits if x["model"]==r["model"] and x["heads"]==r["heads"]]
            assert len(rr)==9 and {int(x["case"]) for x in rr}=={50,105,160}
            for metric in ["k_rmse","mf6_rmse","mf6_at_mean_lnK","disc_rmse","mf6_q95"]:
                close(avg(rr,metric),r[metric])
            results[r["model"],int(r["heads"])]=float(r["mf6_rmse"])
    expected = {"epoch96":.7130,"dynamic_ramp":.6190,"epoch96_d48":.4936,"dynamic_ramp_d48":.4587}
    for k,v in expected.items():
        close(results[k,900],v,.00005)
    reduction=100*(1-results["dynamic_ramp_d48",900]/results["epoch96",900])
    print("9,792 paired draws, 153 fits, 900-head MF6 RMSE reduction %.1f%%." % reduction)


if __name__ == "__main__":
    assert __debug__, "Run without -O"
    check_schedule()
    check_fits()
    check_replays()
