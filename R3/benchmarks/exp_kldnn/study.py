"""Shared paths and split contract for this isolated R3 experiment."""
import csv
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
AC = ROOT / "R3/exp_ac"
BENCH = HERE.parent / "exp_vidgp_picd"
RELEASE = ROOT / "WR_rebuild"
OUT = HERE / "runs"
OUT.mkdir(exist_ok=True)
SOURCE = RELEASE / "outputs/mf6_highcontrast_physics_surrogate"
DATASET = SOURCE / "data/mf6_pilot_dataset.npz"
CACHE = OUT / ".cache"
CACHE.mkdir(exist_ok=True)
for key in ("TMP", "TEMP", "TMPDIR", "MPLCONFIGDIR", "CUDA_CACHE_PATH", "TORCH_HOME",
            "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "NUMBA_CACHE_DIR"):
    os.environ[key] = str(CACHE)
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np

FIG, COMMON = "figure8_learned", "common_idw"
REPS = (50, 105, 160)
IDS = tuple(b + j for b in REPS for j in range(5))
TRAIN = tuple(i for i in range(165) if i not in IDS)
LAYOUTS = {COMMON: IDS, FIG: REPS}
SCENARIOS = ("smooth", "mixed", "stripe")


def dataset(ids):
    """Subset before returning anything to training. No use of archive stats."""
    with np.load(DATASET, allow_pickle=False) as a:
        np.testing.assert_array_equal(a["case_id"], np.arange(165))
        assert tuple(np.flatnonzero(a["split"] == "train")) == TRAIN
        assert tuple(np.flatnonzero(a["split"] == "eval")) == IDS
        assert tuple(a["scenario"]) == tuple(s for s in SCENARIOS for _ in range(55))
        x, h = a["x"][list(ids)], a["head"][list(ids)]
        np.testing.assert_array_equal(a["logk"][list(ids)], x[:, 0])
    assert x.shape == (len(ids), 6, 150, 150) and h.shape == (len(ids), 150, 150)
    assert np.isfinite(x).all() and np.isfinite(h).all()
    np.testing.assert_array_equal(x[:, 2, :, 0], h[:, :, 0])
    np.testing.assert_array_equal(x[:, 3, :, -1], h[:, :, -1])
    return x, h


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def read_json(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def npz(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def score(truth, pred):
    ref, out = np.asarray(truth, np.float64), np.asarray(pred, np.float64)
    assert ref.shape == out.shape == (150, 150) and np.isfinite(out).all()
    mse = ((out-ref)**2).mean()
    return float(np.sqrt(mse)), float(1-mse/ref.var())


def avg(rows, key):
    vals = [r[key] for r in rows]
    if any(v is None for v in vals):
        assert all(v is None for v in vals)
        return None
    return math.fsum(vals) / len(rows)


def cuda_setup():
    import torch
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError("Use CUDA and Python without -O")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    return dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                cuda=torch.version.cuda, python=sys.version.split()[0], numpy=np.__version__,
                gpu_mib=torch.cuda.get_device_properties(0).total_memory / 2**20)
