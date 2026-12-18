"""Re-evaluate the 15 archived density cases with the Table S6 point-estimate convention.
Only the output CSV and a private per-run solver scratch folder are written. No retraining.
Set MF6_EXE to your MODFLOW 6 executable or put mf6 on PATH.
"""
from pathlib import Path
import csv
import json
import shutil
import struct
import subprocess
import tempfile

import numpy as np

import os
HERE = Path(__file__).resolve().parent
OUT = HERE / "runs"
OUT.mkdir(exist_ok=True)
R = HERE.parent
AC = R / "exp_ac"
EXE = Path(shutil.which(os.environ.get("MF6_EXE", "mf6")) or "mf6").resolve()
CASES = json.loads((AC / "block_a_protocol.json").read_text("utf-8-sig"))["cases"]
SEEDS = (20260927, 20260928, 20260929)

def rmse(v):
    return float(np.sqrt(np.mean(np.square(v.astype(float)))))

def read_head(path):
    raw = path.read_bytes()
    header = struct.unpack("<iidd16siii", raw[:52])
    assert header[:4] == (1, 1, 1., 1.) and header[4].strip() == b"HEAD" and header[5:] == (150,150,1)
    grid = np.frombuffer(raw[52:], dtype="<f8").reshape(150,150)
    assert np.isfinite(grid).all()
    return grid.astype(np.float32)

def replay(ws, cid, checks):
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
    results = []
    for seed in SEEDS:
        for n in (0,300,900):
            with np.load(R / f"diagnostics/subset/A1_{cid:04d}_baseline_joint_h{n}_{seed}.npz") as posterior:
                k = posterior["logk_mean"]
                prediction = posterior["head_mean"]
                assert posterior["n_head_used"] == n and posterior["case_id"] == cid
            with (ws / "gwf_case.npf").open("w",encoding="ascii") as f:
                f.write(prefix + "INTERNAL  FACTOR  1.0\n")
                np.savetxt(f, np.exp(k), fmt="%16.8f")
                f.write("END griddata\n")
            proc = subprocess.run([str(EXE)],cwd=ws,capture_output=True,timeout=60)
            assert proc.returncode == 0 and b"normal termination" in proc.stdout.lower(), proc.stdout[-600:]
            h = read_head(ws / "gwf_case.hds")
            np.testing.assert_array_equal(h[:,[0,-1]], head[:,[0,-1]])
            ph = h.astype(float) - head
            sur = prediction.astype(float) - head
            reference_error = abs(rmse(ph)-checks[cid,seed]) if n==300 else None
            if n==300:
                assert reference_error < 1e-5, (cid,seed,rmse(ph),checks[cid,seed])
            results.append(dict(case=cid,seed=seed,n_heads=n,logk_rmse=rmse(k.astype(float)-logk),
                                unet_rmse=rmse(sur),mf6_rmse=rmse(ph),
                                unet_unobserved_rmse=rmse(sur[omitted]),mf6_unobserved_rmse=rmse(ph[omitted]),
                                n_unobserved=int(omitted.sum()),s6_check_abs_diff_m=reference_error))
    return results

def report(rows):
    def v(key):
        return np.array([row[key] for row in rows]).reshape(len(CASES),3,3).mean(1)
    print("Largest absolute difference from 45 S6 scores (m)",max(row["s6_check_abs_diff_m"] or 0 for row in rows))
    for key in ("logk_rmse","unet_rmse","mf6_rmse","unet_unobserved_rmse","mf6_unobserved_rmse"):
        data=v(key)
        avg=data.mean(0)
        print(key,avg,"drop %",100*(1-avg[1:]/avg[0]),"better vs 0", (data[:,1:]<data[:,[0]]).sum(0))
        print("means by scenario",data.reshape(3,5,3).mean(1))
    print("case | log K | U-Net | MF6")
    for i,cid in enumerate(CASES):
        print(cid,*[v(k)[i].round(5) for k in ("logk_rmse","unet_rmse","mf6_rmse")])

if __name__=="__main__":
    with (R / "benchmarks/exp_vidgp_picd/verified_fits.csv").open(encoding="utf-8-sig") as f:
        checks={(int(x["case_id"]),int(x["seed"])):float(x["mf6_rmse"]) for x in csv.DictReader(f)
                if x["method_id"]=="a1" and x["layout"]=="common_idw"}
    assert len(checks)==45
    rows=[]
    with tempfile.TemporaryDirectory(prefix="wr_density_",dir=OUT) as temp:
        for cid in CASES:
            rows.extend(replay(Path(temp),cid,checks))
            print("Completed",cid,flush=True)
    with (OUT / "density_mf6_135.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report(rows)
