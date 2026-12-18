from pathlib import Path
import os, sys, csv, json, time
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = WORK.parent
REL = ROOT / 'WR_rebuild'
DATA = REL / 'outputs/mf6_highcontrast_physics_surrogate'
BASE = HERE / 'runs'
T1 = BASE / 'test1_physics_surrogate'
T2 = BASE / 'test2_discrepancy_likelihood'
for d in (T1,T2):
    d.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(WORK/'exp_b'))
sys.path.insert(0,str(REL/'scripts'))

def checkpoint(name):
    """Use a local retraining when available, otherwise the published checkpoint."""
    local=T1/name
    return local if (local/'best_composite.pt').is_file() else HERE/T1.name/name

def selection():
    f=T1/'selection.json'
    return read(f if f.exists() else HERE/T1.name/'selection.json')['name']

sys.dont_write_bytecode=True
cache=BASE/'cache'
cache.mkdir(exist_ok=True)
for k in ('TEMP','TMP','TMPDIR','MPLCONFIGDIR','CUDA_CACHE_PATH','TORCH_HOME','XDG_CACHE_HOME','TORCHINDUCTOR_CACHE_DIR'):
    os.environ[k]=str(cache)
os.environ.update(MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item()),encoding='utf-8')
def table(p,rows):
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def note(*args):
    print(time.strftime('%Y-%m-%d %H:%M:%S'),*args,flush=True)
