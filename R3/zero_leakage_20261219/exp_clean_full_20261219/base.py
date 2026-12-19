from pathlib import Path
import os,sys,json,csv,math,time,types,ast,subprocess,inspect
D=Path(__file__).resolve().parent
W=D.parent
R=W.parents[1]
assert D.name=='exp_clean_full_20261219' and D==Path.cwd() and sys.dont_write_bytecode
assert Path(sys.executable)==R/'.venv_bayes/Scripts/python.exe'
for k in 'TMP TEMP TMPDIR CUDA_CACHE_PATH MPLCONFIGDIR TORCH_HOME TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR XDG_CACHE_HOME NUMBA_CACHE_DIR'.split():
    assert Path(os.environ[k])==D/'cache',k
OLD=W/'exp_diag_clean_20261219'
C=W/'exp_rerun_tests/full_rerun_c'
AC=W/'exp_ac'
FIG=AC/'block_c_inputs/figure8_learned'
A=AC/'block_a_inputs'
KL=W/'exp_kldnn'
VP=W/'exp_vidgp_picd'
B=W/'exp_b'
REL=R/'github_release/physics-guided-bayesian-groundwater-inversion/WR_rebuild'
ARCH=R/'WR_article_final_20260826/WR_rebuild'
DATA=REL/'outputs/mf6_highcontrast_physics_surrogate'
MF6=R/'mf6.7.0_win64/bin/mf6.exe'
sys.path[:0]=[str(REL/'scripts'),str(ARCH/'scripts')]
import numpy as np
REPS=(50,105,160)
TEST=[i+j for i in REPS for j in range(5)]
TRAIN=[i for i in range(165) if i not in TEST]
SEED=20260625
SEEDS=(20260927,20260928,20260929)
def read(p):return Path(p).read_text(encoding='utf-8-sig')
def js(p):return json.loads(read(p))
def npz(p):
    with np.load(p,allow_pickle=False) as f:return dict(f)
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def local(p):
    p=Path(p).resolve()
    assert p.is_relative_to(D)
    p.parent.mkdir(parents=True,exist_ok=True)
    return p
def write(p,x):
    p=local(p);q=p.with_suffix('.tmp')
    q.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False,default=lambda z:str(z) if isinstance(z,Path) else z.tolist())+'\n',encoding='utf8')
    q.replace(p)
def table(p,r):
    p=local(p);q=p.with_suffix('.tmp')
    with q.open('w',encoding='utf-8-sig',newline='') as f:
        h=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in r for k in x)))
        h.writeheader();h.writerows(r)
    q.replace(p)
def finite(x):
    for k,v in x.items():
        a=np.asarray(v)
        assert a.dtype.kind!='O' and (a.dtype.kind in 'US' or np.isfinite(a).all()),k
def save(p,**x):
    finite(x)
    p=local(p);q=p.with_suffix('.tmp.npz')
    np.savez(q,**x);q.replace(p)
def note(*args):print(time.strftime('%Y-%m-%d %H:%M:%S'),*args,flush=True)
def metrics(truth,pred):
    y=np.asarray(truth,float);p=np.asarray(pred,float)
    assert y.shape==p.shape and np.isfinite(y+p).all()
    mse=np.mean((p-y)**2)
    return float(np.sqrt(mse)),float(1-mse/np.var(y))
def defs(p,names,env,changes=()):
    if isinstance(names,str):names=names.split()
    src=read(p)
    for a,b in changes:
        assert src.count(a)==1,(a,src.count(a))
        src=src.replace(a,b)
    tree=ast.parse(src)
    tree.body=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert {n.name for n in tree.body}==set(names),set(names)-{n.name for n in tree.body}
    e=env.copy()
    exec(compile(tree,str(p),'exec'),e)
    return types.SimpleNamespace(**{k:e[k] for k in names})
FZ=js(OLD/'frozen.json')
assert FZ['T']==TRAIN and FZ['held_out']==TEST and sorted(FZ['F']+FZ['V'])==TRAIN and len(FZ['V'])==30
DISC=FZ['sigma_disc_val'];EFF=FZ['sigma_eff']
assert EFF==np.hypot(.30,DISC) and abs(DISC-.5621683)<1e-7 and abs(EFF-.6372073)<1e-7
def inputs(i,fig=False):
    f=npz((FIG if fig else A)/f'input_{i:04d}.npz')
    if fig:
        f['learned']=npz(OLD/'prior_predictions150.npz')['table2'][REPS.index(i)]
    return f
def network(kind='forward'):
    import torch,run_mf6_pilot_experiments as m
    assert 'RTX 5060' in torch.cuda.get_device_name()
    x=torch.load(OLD/f'{kind}150.pt',weights_only=True,map_location='cpu')
    assert x['epoch']==FZ[kind]['selected']['epoch']==(144 if kind=='forward' else 13)
    assert x['fit_ids']==TRAIN and not x['validation_ids'] and x['stats']==FZ[kind]['refit']['stats']
    assert FZ[kind]['selected']['fit_ids']==FZ['F'] and FZ[kind]['selected']['validation_ids']==FZ['V']
    if kind=='forward':
        assert x['factor']==1
        net=m.UNetSmall(base=32)
    else:
        net=sparse_module().SparseInverseUNet(base=32)
    net.load_state_dict(x['model'])
    return net.cuda().eval().requires_grad_(False),x['stats']
def sparse_module():
    import importlib.util
    spec=importlib.util.spec_from_file_location('sparse_orig',ARCH/'scripts/run_sparse_head_inverse_unet_experiment.py')
    sp=importlib.util.module_from_spec(spec);spec.loader.exec_module(sp)
    return sp
