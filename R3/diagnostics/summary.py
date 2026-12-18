"""Aggregate by aquifer and by seed; never treat individual cells as independent replicates."""
from density_mf6 import OUT, CASES, SEEDS
import csv
import numpy as np

def read_rows(name):
    with (OUT / name).open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    indexed={(int(r["case"]),int(r["seed"]),int(r["n_heads"])):r for r in rows}
    assert len(indexed)==len(rows)==135
    return indexed

def collect(rows,key):
    return np.array([[[float(rows[c,s,n][key]) for n in (0,300,900)] for s in SEEDS] for c in CASES])

base=read_rows("density_mf6_135.csv")
pair=read_rows("paired_replay_135.csv")
summary=[]
by_case=[dict(case_id=c) for c in CASES]
for data,keys in [(base,("logk_rmse","unet_rmse","mf6_rmse","mf6_unobserved_rmse","unet_unobserved_rmse")),
                  (pair,("unet_at_mean_logk","unet_4","mf6_4","unet_8","mf6_8","discrepancy_8"))]:
    for key in keys:
        x=collect(data,key)
        mean_rmse=x.mean(1)
        overall=mean_rmse.mean(0)
        mse=(x**2).mean(0)
        skill=(1-mse/mse[:,[0]]).mean(0)
        loo=np.array([np.delete(mean_rmse,i,axis=0).mean(0) for i in range(len(CASES))])
        loo_pct=100*(1-loo/loo[:,[0]])
        for j,n in enumerate((0,300,900)):
            row=dict(metric=key,n_heads=n,mean_rmse=overall[j],pct_drop_vs_zero=100*(1-overall[j]/overall[0]),
                     mse_skill_vs_zero=skill[j],better_than_zero_count=int(sum(mean_rmse[:,j]<mean_rmse[:,0])) if n else "",
                     drop_min_leave_one_case_out=loo_pct[:,j].min(),drop_max_leave_one_case_out=loo_pct[:,j].max())
            summary.append(row)
            for i,v in enumerate(mean_rmse[:,j]):
                by_case[i][f"{key}_{n}"]=v
for name,rows in (("summary.csv",summary),("by_case.csv",by_case)):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
for r in summary:
    if r["metric"] in ("unet_rmse","mf6_rmse","unet_8","mf6_8","discrepancy_8"):
        print(r["metric"],r["n_heads"],*[round(r[k],6) for k in ("mean_rmse","pct_drop_vs_zero","mse_skill_vs_zero","drop_min_leave_one_case_out","drop_max_leave_one_case_out")])
