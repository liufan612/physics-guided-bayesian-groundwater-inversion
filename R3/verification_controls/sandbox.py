"""Repository-relative paths for the synthetic controls. Outputs stay under runs/."""
import os,sys,math,json,time,csv,types
from pathlib import Path
HERE=Path(__file__).resolve().parent
W=HERE.parent
ROOT=W.parent
F=HERE/'runs'
E=W/'verification'
CACHE=F/'cache'
CACHE.mkdir(parents=True,exist_ok=True)
sys.dont_write_bytecode=True
for k in ('TEMP','TMP','TMPDIR','MPLCONFIGDIR','CUDA_CACHE_PATH','TORCH_HOME','XDG_CACHE_HOME','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','NUMBA_CACHE_DIR'):
    os.environ[k]=str(CACHE)
os.environ.update(MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
A=W/'exp_ac'
B=W/'exp_b'
N=W/'exp_nk'
V=W/'benchmarks/exp_vidgp_picd'
C1,C2,C3=[F/x for x in ('c1_svi_nuts','c2_modern_baselines','c3_sensitivity_and_nk')]
for folder in (C1,C2,C3):
    folder.mkdir(exist_ok=True,parents=True)
T1,T2=[E/x for x in ('test1_physics_surrogate','test2_discrepancy_likelihood')]
CK=T1/'dynamic_ramp/best_composite.pt'
REL=ROOT/'WR_rebuild'
DATA=REL/'outputs/mf6_highcontrast_physics_surrogate'
SIG=math.hypot(.3,.48)
sys.path.insert(0,str(REL/'scripts'))
def rd(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as h: return list(csv.DictReader(h))
def save(p,obj):
    assert p.resolve().is_relative_to(F)
    def convert(x):
        if isinstance(x,Path): return x.resolve().relative_to(ROOT).as_posix()
        return x.tolist()
    s=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=convert)
    p.write_text(s+'\n',encoding='utf-8')
def table(p,data):
    assert p.resolve().is_relative_to(F)
    with p.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for x in data for k in x)))
        w.writeheader()
        w.writerows(data)
def note(*x): print(time.strftime('%F %T') if os.name!='nt' else time.strftime('%Y-%m-%d %H:%M:%S'),*x,flush=True)
def load_local(p,changes=(),name=None):
    mod=types.ModuleType(name or p.stem)
    mod.__file__=str(p)
    src=p.read_text(encoding='utf-8-sig')
    for old,new in changes:
        assert src.count(old)==1,(old,src.count(old))
        src=src.replace(old,new)
    sys.modules[mod.__name__]=mod
    exec(compile(src,str(p),'exec'),mod.__dict__)
    return mod
def pathcode(p): return 'Path('+repr(str(p))+')'
def setupB():
    """Read the compressed public inputs without a preceding benchmark rerun."""
    sys.path.insert(0,str(B))
    import run_block_b_3case_svi_nuts as b
    def published_inputs(cid):
        a=b.arrays(b.ARCH/'figure_source_data/benchmark_inputs.npz')
        if cid != 160:
            a.update(b.arrays(B/f'benchmark/{b.CASES[cid]}_{cid}/inputs.npz'))
        return a
    b.published_inputs=published_inputs
    return b
def cuda_net():
    import torch,run_mf6_pilot_experiments as pilot
    assert torch.cuda.is_available(), 'CUDA is required'
    x=torch.load(CK,map_location='cpu',weights_only=True)
    assert x['epoch']==178 and x['factor']==1 and not x.get('hard',False)
    net=pilot.UNetSmall(base=32).cuda()
    net.load_state_dict(x['model'])
    return net.eval().requires_grad_(False),x['stats']
def target1(b,bm,cid,dataset,net,stats,device,inverse=None):
    import numpy as np
    inp=b.published_inputs(cid)
    cfg=rd((b.ARCH if cid==160 else B/f'benchmark/{b.CASES[cid]}_{cid}')/'benchmark_config.json')
    assert cfg['target']['case_id']==cid and cfg['svi_target_checksum']==cfg['mcmc_target_checksum']
    for key in ('basis','eigenvalues','prior_mean','truth_logk','truth_head'):
        assert bm.sha256_array(inp[key])==cfg['target']['shared_hashes'][key],key
    for k,t in (("k","logk"),("head","head")):
        np.testing.assert_array_equal(dataset[t][cid],inp['truth_'+t])
        np.testing.assert_array_equal(inp['truth_'+t][tuple(inp[k+'_points'].T)],inp[k+'_values'])
    inp['x_template']=dataset['x'][cid].astype(np.float32)
    checks=dict(case_id=cid,matched_inputs=True)
    if inverse is not None:
        import numpy as np
        fresh=bm.sparse_inverse_prior(inverse,inp['x_template'],inp['truth_head'],inp['truth_logk'],inp['k_points'],inp['head_points'],dataset['stats'],device)
        checks['prior_recomputed_max_abs']=float(np.max(abs(fresh-inp['prior_mean'])))
        checks['used']='saved prior_mean checked against the benchmark configuration'
    import torch
    t=bm.SharedPosteriorTarget(net,inp['x_template'],inp['prior_mean'],inp['truth_logk'],inp['truth_head'],inp['k_points'],inp['head_points'],stats,torch.from_numpy(inp['basis']),torch.from_numpy(inp['eigenvalues']),64,.18,.2,SIG,device)
    return t,inp,checks
