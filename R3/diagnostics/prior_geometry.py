"""Checks the admissible log K subspaces without refitting or altering archived results."""
from density_mf6 import OUT, R, AC, CASES, SEEDS, rmse
import csv
import json
import numpy as np

def matrix(path):
    with np.load(path) as f:
        B=f["basis"].astype(float).reshape(64,-1).T
        assert np.linalg.matrix_rank(B)==64 and f["eigenvalues"].min()>0
    return B

def projection(Y,m,Q):
    y=Y-m
    return y-Q@(Q.T@y)

def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def mean_bias_check():
    ac=AC/"block_a_inputs"
    B=matrix(ac/"basis_20260926_lc12.npz")
    Q=np.linalg.qr(B,mode="reduced")[0]
    Qplus=np.linalg.qr(np.column_stack((B,np.ones(len(B)))),mode="reduced")[0]
    const=json.loads((AC/"block_a_protocol.json").read_text(encoding="utf-8-sig"))["constant_float32"]
    print("largest absolute column mean",abs(B.mean(0)).max())
    rows=[]
    for cid in CASES:
        with np.load(ac/f"input_{cid:04d}.npz") as f:
            truth=f["true"].astype(float).ravel()
            idw=f["idw"].astype(float).ravel()
        for label,mu,run in (("constant",np.full_like(truth,const),"A2_{:04d}_constant018"),
                             ("idw",idw,"A1_{:04d}_baseline")):
            error=projection(truth,mu,Q)
            plus=projection(truth,mu,Qplus)
            errors=[]
            for seed in SEEDS:
                with np.load(R/"diagnostics/subset"/(run.format(cid)+f"_joint_h300_{seed}.npz")) as f:
                    y=f["logk_mean"].astype(float).ravel()
                errors.append((rmse(y-truth),abs(y.mean()-mu.mean())))
            rows.append(dict(case=cid,prior=label,true_mean=truth.mean(),prior_mean=mu.mean(),
                             abs_mean_bias=abs(truth.mean()-mu.mean()),max_mean_shift=max(v[1] for v in errors),
                             projection_rmse=rmse(error),projection_plus_intercept_rmse=rmse(plus),
                             mean_fitted_rmse=np.mean([v[0] for v in errors]),
                             mean_fitted_mse=np.mean([v[0]**2 for v in errors])))
    for label in ("constant","idw"):
        def col(k): return np.array([row[k] for row in rows if row["prior"]==label])
        err=(col("projection_rmse")**2).sum()
        plus=(col("projection_plus_intercept_rmse")**2).sum()
        print(label,"true means", col("true_mean").min(),col("true_mean").max(),
              "mean MAE",col("abs_mean_bias").mean(),"max mean shift",col("max_mean_shift").max())
        print("projection RMSE, with intercept, % reduction in pooled residual SSE, fitted RMSE, % of fitted SSE",
              col("projection_rmse").mean(),col("projection_plus_intercept_rmse").mean(),
              100*(1-plus/err),col("mean_fitted_rmse").mean(),100*err/col("mean_fitted_mse").sum())
    write("projection_15cases.csv",rows)
    return Q

def check_table2(q_a):
    source=AC/"block_c_inputs/figure8_learned"
    Q=np.linalg.qr(matrix(source/"basis_20260625_lc12.npz"),mode="reduced")[0]
    print("smallest principal cosine",np.linalg.svd(q_a.T@Q,compute_uv=False).min())
    with (R/"benchmarks/exp_kldnn/comparison_by_case.csv").open(encoding="utf-8-sig") as f:
        by_case={(int(d["case_id"]),d["method_id"]):float(d["k_rmse"]) for d in csv.DictReader(f)
                 if d["layout"]=="figure8_learned"}
    rows=[]
    for cid in (50,105,160):
        with np.load(source/f"input_{cid:04d}.npz") as f:
            truth,idw,learned=[f[k].astype(float).ravel() for k in ("true","idw","learned")]
        row=dict(case=cid,idw_rmse=rmse(truth-idw),learned_prior_rmse=rmse(truth-learned),
                 joint_svi_rmse=by_case[cid,"learned"],picd_rmse=by_case[cid,"picd"],
                 idw_basis_min_rmse=rmse(projection(truth,idw,Q)),
                 learned_basis_min_rmse=rmse(projection(truth,learned,Q)))
        print(row)
        rows.append(row)
    write("prior_comparison_3cases.csv",rows)
    a,b,c=np.array([[row[k] for k in ("idw_rmse","learned_prior_rmse","joint_svi_rmse")] for row in rows]).mean(0)
    print("IDW / learned / fitted",a,b,c,"descriptive split",(a-b)/(a-c))

if __name__=="__main__":
    check_table2(mean_bias_check())
