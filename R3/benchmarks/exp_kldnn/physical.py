"""Recover original stresses, run MF6 in fresh local directories and verify binary heads."""
from study import OUT, ROOT, RELEASE, IDS, SCENARIOS, dataset, write_json, npz
import sys
import time
import os
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np

sys.path.insert(0, str(RELEASE / "scripts"))
import run_mf6_pilot_experiments as pilot

MF6 = Path(os.environ.get("MF6_EXE") or shutil.which("mf6") or "mf6").resolve()
CFG = pilot.make_config("journal_highcontrast_train")


def stresses(x):
    rng = np.random.default_rng(CFG.seed)
    out = {}
    for i in range(165):
        k = pilot.sample_logk(SCENARIOS[i//55], CFG, rng).astype("f")
        l = pilot.make_left_boundary(CFG, rng).astype("f")
        rch, wells, q = pilot.sample_source_sink_field(CFG, rng)
        if i in IDS:
            np.testing.assert_array_equal(pilot.build_input(k, l, q, CFG), x[IDS.index(i)])
            out[i] = l, rch, wells
    return out


def inspect_run(ws, logk, head):
    lst = (ws / "mfsim.lst").read_bytes().lower()
    assert b"normal termination" in lst and b"failed to converge" not in lst
    raw = (ws / "gwf_case.npf").read_text(encoding="ascii").lower()
    block = raw.split("internal")[-1].splitlines()[1:]
    cells = np.fromstring(" ".join(t for t in block if "end griddata" not in t), sep=" ").reshape(150, 150)
    np.testing.assert_allclose(cells, np.exp(logk), rtol=1.e-6, atol=1.e-8)
    f = pilot.flopy.utils.HeadFile(str(ws / "gwf_case.hds"))
    try:
        assert f.get_kstpkper() == [(0, 0)] and f.get_times() == [1.]
        binary = f.get_data(kstpkper=(0, 0))[0]
    finally:
        f.close()
    assert np.isfinite(binary).all() and np.abs(binary).max() < 1000
    np.testing.assert_array_equal(binary.astype("f"), head)
    return float(np.abs(cells - np.exp(logk)).max())


def run_mf6(logk, stress, label):
    if not MF6.is_file():
        raise FileNotFoundError("Set MF6_EXE to the MODFLOW 6 executable or place mf6 on PATH.")
    # The archive wrapper clears existing directories. Only pass unused child paths.
    ws = OUT / "mf6_runs" / (label + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    assert not ws.exists() and OUT in ws.resolve().parents
    assert logk.shape == (150, 150) and np.isfinite(logk).all()
    t = time.perf_counter()
    h = pilot.run_mf6_case(logk, *stress, CFG, MF6, ws)
    dt = time.perf_counter() - t
    err = inspect_run(ws, logk, h)
    np.testing.assert_array_equal(h[:, 0], stress[0])
    np.testing.assert_array_equal(h[:, -1], CFG.right_head)
    return h, dict(workspace=ws.relative_to(OUT).as_posix(), mf6_seconds=dt,
                   normal_termination=True, nonfinite_heads=int((~np.isfinite(h)).sum()),
                   npf_max_abs_k_error=err, binary_matches_float32=True)


def replay_truth():
    x, h = dataset(IDS)
    stress = stresses(x)
    (OUT / "truth").mkdir(exist_ok=True)
    results = []
    for pos, cid in enumerate(IDS):
        a, record = run_mf6(x[pos, 0], stress[cid], f"truth_{cid:04d}")
        np.testing.assert_array_equal(a, h[pos])
        path = f"truth/case_{cid:04d}.npz"
        np.savez(OUT / path, case_id=cid, mf6_head=a, **record)
        results.append(dict(case_id=cid, fields=path, max_abs_m=float(np.max(np.abs(a-h[pos]))), **record))
        print(cid, "truth replay", results[-1]["max_abs_m"], flush=True)
    write_json("truth_replay.json", dict(flopy=pilot.flopy.__version__, executable=MF6.name,
                                        generator_seed=CFG.seed, cases=results))


def posterior_means():
    """Run one independent physical simulation at exp(mean ln K) for each fit."""
    from study import LAYOUTS, read_json
    x, truth = dataset(IDS)
    stress = stresses(x)
    (OUT / "fields").mkdir(exist_ok=True)
    inv = read_json("inversions.json")
    assert [(r["layout"],r["case_id"]) for r in inv["runs"]] == [
        (l, c) for l, ids in LAYOUTS.items() for c in ids]
    results = []
    for row in inv["runs"]:
        layout, cid = row["layout"], row["case_id"]
        idx = IDS.index(cid)
        prior_replay = npz(OUT/f"truth/case_{cid:04d}.npz")
        np.testing.assert_array_equal(prior_replay["mf6_head"], truth[idx])
        v = npz(OUT / row["fit"])
        assert int(v["case_id"]) == cid and str(v["layout"]) == layout
        label = f"{layout}_{cid:04d}"
        h, rec = run_mf6(v["logk_mean"], stress[cid], label)
        path = f"fields/{label}.npz"
        np.savez_compressed(OUT / path, **v, true=x[idx,0], head_true=truth[idx], mf6_head=h, **rec)
        results.append(dict(layout=layout, case_id=cid, fields=path, **rec))
        print(label, "normal termination", rec["mf6_seconds"], flush=True)
    write_json("posterior_replay.json", results)


if __name__ == "__main__":
    if "--posterior" in sys.argv:
        posterior_means()
    else:
        replay_truth()
