"""Matched U-Net versus MF6 replay at the same ln K point estimate and the same eight posterior draws.
Additional diagnostic using the frozen checkpoint. See README for scope.
"""
from density_mf6 import OUT, AC, R, CASES, SEEDS, EXE, rmse, read_head
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import shutil
import subprocess
import tempfile

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
class UNetSmall(nn.Module):
    """Same layer names and operations as the 6-channel release network."""
    def __init__(self):
        super().__init__()
        def block(i,o):
            return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.GELU(),nn.Conv2d(o,o,3,padding=1),nn.GELU())
        self.e1,self.e2,self.e3=block(6,32),block(32,64),block(64,128)
        self.up2,self.up1=nn.ConvTranspose2d(128,64,2,2),nn.ConvTranspose2d(64,32,2,2)
        self.d2,self.d1,self.out=block(128,64),block(64,32),nn.Conv2d(32,1,1)
    def forward(self,x):
        def merge(a,b):
            if a.shape[-2:]!=b.shape[-2:]:
                a=F.interpolate(a,size=b.shape[-2:],mode="bilinear",align_corners=False)
            return torch.cat((a,b),1)
        a=self.e1(x)
        b=self.e2(F.max_pool2d(a,2))
        c=self.e3(F.max_pool2d(b,2))
        y=self.d2(merge(self.up2(c),b))
        return self.out(self.d1(merge(self.up1(y),a)))[:,0]


def physical(ws, cid, fields):
    ref = R / "diagnostics/mf6_inputs" / f"{cid:04d}"
    with np.load(AC / f"block_a_inputs/input_{cid:04d}.npz") as inp:
        head = inp["head_true"]
        logk = inp["true"]
        omitted = np.ones_like(head, dtype=bool)
        omitted[:,[0,-1]] = False
        omitted[tuple(inp["head_points"].T)] = False
    np.testing.assert_array_equal(read_head(ref / "gwf_case.hds"), head)
    for fname in ("mfsim.nam","gwf_case.nam","gwf_case.dis","gwf_case.ic","gwf_case.ims",
                  "gwf_case.oc","gwf_case.chd","gwf_case.rcha","gwf_case.wel","gwf_case.tdis"):
        shutil.copyfile(ref / fname, ws / fname)
    original = (ref / "gwf_case.npf").read_text("ascii")
    prefix, values = original.split("INTERNAL  FACTOR  1.0\n")
    k_truth = np.fromstring(values.split("END griddata")[0], sep=" ").reshape(150,150)
    np.testing.assert_allclose(k_truth, np.exp(logk), rtol=1e-6, atol=1e-8)
    out=[]
    for k in fields:
        with (ws / "gwf_case.npf").open("w",encoding="ascii") as stream:
            stream.write(prefix + "INTERNAL  FACTOR  1.0\n")
            np.savetxt(stream,np.exp(k),fmt="%16.8f")
            stream.write("END griddata\n")
        proc=subprocess.run([str(EXE)],cwd=ws,capture_output=True,timeout=90)
        assert proc.returncode==0 and b"normal termination" in proc.stdout.lower(),proc.stdout[-500:]
        grid=read_head(ws/"gwf_case.hds")
        np.testing.assert_array_equal(grid[:,[0,-1]],head[:,[0,-1]])
        out.append(grid)
    return np.array(out,dtype=float)

def evaluate(cid):
    rows=[]
    with np.load(AC/f"block_a_inputs/input_{cid:04d}.npz") as src:
        obs=src["head_true"].astype(float)
        initial=src["idw"]
        other=src["x_other"]
    with tempfile.TemporaryDirectory(prefix="paired_",dir=OUT) as folder:
        for seed in SEEDS:
            for n in (0,300,900):
                with np.load(R/f"diagnostics/subset/A1_{cid:04d}_baseline_joint_h{n}_{seed}.npz") as fit:
                    z=fit["z"]
                    k=initial+np.einsum("ij,jkl->ikl",z*coeff,basis,optimize=False)
                    np.testing.assert_allclose(k.mean(axis=0),fit["logk_mean"],rtol=0,atol=5e-6)
                    km=fit["logk_mean"]
                    original=fit["head_mean"]
                with torch.inference_mode():
                    fields=np.concatenate([k,km[None]])
                    x=np.concatenate([fields[:,None],np.broadcast_to(other,(201,5,150,150))],axis=1)
                    h=torch.cat([net((q.to(device)-mu)/sd) for q in torch.tensor(x).split(20)])
                    h=(h*stats["head_std"]+stats["head_mean"]).cpu().numpy().astype(float)
                reproduction=rmse(h[:200].mean(0)-original)
                assert reproduction<1.e-4,reproduction
                mf=physical(Path(folder),cid,k[:8])
                row=dict(case=cid,seed=seed,n_heads=n,unet_at_mean_logk=rmse(h[200]-obs),unet_reproduction_m=reproduction)
                for count in (4,8):
                    row[f"unet_{count}"]=rmse(h[:count].mean(0)-obs)
                    row[f"mf6_{count}"]=rmse(mf[:count].mean(0)-obs)
                    row[f"discrepancy_{count}"]=rmse(h[:count].mean(0)-mf[:count].mean(0))
                rows.append(row)
    print("Case",cid,"done",flush=True)
    return rows

if __name__=="__main__":
    torch.set_num_threads(1)
    device="cuda" if torch.cuda.is_available() else "cpu"
    src=R.parent/"WR_rebuild/outputs/mf6_highcontrast_physics_surrogate"
    payload=torch.load(src/"checkpoints/mf6_pilot_unet.pt",map_location="cpu",weights_only=True)
    net=UNetSmall()
    net.load_state_dict(payload["model"])
    net.to(device).eval().requires_grad_(False)
    stats=json.loads((AC/"block_a_protocol.json").read_text(encoding="utf-8-sig"))["checkpoint_stats"]
    mu,sd=[torch.tensor(stats[key],device=device)[None,:,None,None] for key in ("x_mean","x_std")]
    with np.load(AC/"block_a_inputs/basis_20260926_lc12.npz") as f:
        basis=f["basis"]
        eig=f["eigenvalues"]
        coeff=.18*np.sqrt(eig)/np.sqrt(eig.sum())
    print("Environment",torch.__version__,device,np.__version__,flush=True)
    with ThreadPoolExecutor(max_workers=4) as workers:
        rows=[row for results in workers.map(evaluate,CASES) for row in results]
    with (OUT/"paired_replay_135.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for key in list(rows[0])[3:]:
        vals=np.array([x[key] for x in rows]).reshape(15,3,3).mean(1)
        print(key,vals.mean(0), "better", (vals[:,1:]<vals[:,[0]]).sum(0))
    print("Max replication RMSE (m)",max(x["unet_reproduction_m"] for x in rows))
