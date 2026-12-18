"""Run MODFLOW 6 on the same ln K draws used by the surrogate. Reuse only the fixed inputs in isolated working directories."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import numpy as np, subprocess, shutil, concurrent.futures as cf
# Use a new directory for each launch and never clear an existing solver workspace.
sys.path.insert(0,str(REL/'scripts'))
import run_mf6_pilot_experiments as pilot
cfg=pilot.Config(**read(DATA/'config.json'))
exe=shutil.which(os.environ.get("MF6_EXE","mf6"))
if not exe:
    raise FileNotFoundError("Set MF6_EXE or put mf6 on PATH")
exe=Path(exe).resolve()
extra='--likelihood' in sys.argv
dest=(T2 if extra else T1)/'mf6'
payload_folder=T1/'replay_inputs' if not extra else T2/'replay_inputs'
payload_folder.mkdir(exist_ok=True)
dest.mkdir(exist_ok=True)
ws=dest/f'solver_{time.time_ns()}'
ws.mkdir()
workers=5
cases=(50,105,160)
seeds=(20260927,20260928,20260929)
soft=selection()
names=['epoch96',soft,'hard_dynamic_ramp'] if not extra else [f'{m}_d{s}' for m in ['epoch96',soft] for s in ['48','65']]
inputs={cid:dict(np.load(WORK/f'exp_ac/block_a_inputs/input_{cid:04d}.npz')) for cid in cases}
def rmse(x,y):
    return np.sqrt(((x.astype('f8')-y)**2).mean(axis=(-1,-2)))
def run(w,k):
    npf=w/'gwf_case.npf'
    with npf.open('w',encoding='ascii') as f:
        f.write('BEGIN options\nEND options\nBEGIN griddata\n  icelltype\n    CONSTANT 0\n  k\n    INTERNAL FACTOR 1.0\n')
        np.savetxt(f,np.exp(k.astype(np.float32)),fmt='%.9g')
        f.write('END griddata\n')
    proc=subprocess.run([str(exe)],cwd=w,capture_output=True,timeout=90,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    assert proc.returncode==0 and b'Normal termination of simulation' in proc.stdout,(proc.stdout[-500:],proc.stderr)
    with pilot.flopy.utils.HeadFile(str(w/'gwf_case.hds')) as file:
        arr=file.get_data(kstpkper=(0,0))[0].astype('f4')
    assert arr.shape==(150,150) and np.isfinite(arr).all() and np.abs(arr).max()<1e5
    return arr
def chunk(folder,seq):
    return np.stack([run(folder,k) for k in seq])
def coverage(truth,h):
    lo,hi=np.quantile(h,[.025,.975],axis=0)
    return float(np.mean((lo<=truth)&(truth<=hi)))
checks={}
for cid,inp in inputs.items():
    x=inp['x_other']
    folder=ws/str(cid)
    ref=pilot.run_mf6_case(inp['true'],x[1,:,0],x[0],[],cfg,exe,folder)
    for i in range(workers):
        shutil.copytree(folder,ws/f'{cid}_{i}')
    alt=run(ws/f'{cid}_0',inp['true'])
    checks[cid]={'flopy_truth_rmse_m':float(rmse(ref,inp['head_true'])),'template_truth_rmse_m':float(rmse(alt,inp['head_true'])),'template_vs_flopy_m':float(rmse(alt,ref))}
    note(cid,checks[cid])
    assert max(checks[cid].values())<.001
write(dest/'truth_checks.json',checks)
def process(pool,tag,cid):
    payload=dict(np.load(payload_folder/(tag+'.npz')))
    ks,hs=payload['lnK'],payload['heads']
    ins=inputs[cid]
    h0=ins['head_true']
    assert ks.shape==hs.shape==(64,150,150)
    target=dest/(tag+'.npz')
    if not target.exists():
        stack=np.concatenate((ks,payload['lnK_mean'][None]))
        futures=[pool.submit(chunk,ws/f'{cid}_{i}',block) for i,block in enumerate(np.array_split(stack,workers))]
        full=np.concatenate([f.result() for f in futures])
        np.savez(target,heads=full[:-1],head_at_mean=full[-1],ids=payload['ids'])
    with np.load(target) as result:
        np.testing.assert_array_equal(payload['ids'],result['ids'])
        mf=result['heads']
        physmean=result['head_at_mean']
    dr=rmse(hs,mf)
    mr=rmse(mf,h0)
    sr=rmse(hs,h0)
    metrics=dict(k_rmse=float(rmse(payload['lnK_mean'],ins['true'])),k_q95=coverage(ins['true'],ks),
            surrogate_rmse=float(rmse(hs.mean(0,dtype=float),h0)),mf6_rmse=float(rmse(mf.mean(0,dtype=float),h0)),
            mf6_at_mean_lnK=float(rmse(physmean,h0)),disc_rmse=float(dr.mean()),mf6_draw_rmse=float(mr.mean()),
            surrogate_q95=coverage(h0,hs),mf6_q95=coverage(h0,mf),
            mf6_gaussian95=float((np.abs(mf.mean(0,dtype=float)-h0)<=1.96*mf.std(0,dtype=float)).mean()),
            surrogate_gaussian95=float((np.abs(hs.mean(0,dtype=float)-h0)<=1.96*hs.std(0,dtype=float)).mean()))
    return metrics,[dict(draw=j,discrepancy_m=d,surrogate_error_m=s,mf6_error_m=m) for j,d,m,s in zip(payload['ids'],dr,mr,sr)]
def prepare_extra(row,tag):
    import torch
    from train_utils import model_for
    name,cid,nh,seed=[row[key] for key in ['model','case','heads','seed']]
    source=T2/name/f'{cid}_{nh}_{seed}.npz'
    if not source.exists(): raise FileNotFoundError(source)
    with np.load(source) as f: v=dict(f)
    assert float(v['disc'])==int(name[-2:])/100
    cp=DATA/'checkpoints/mf6_pilot_unet.pt' if name.startswith('epoch96') else checkpoint(soft)/'best_composite.pt'
    payload=torch.load(cp,map_location='cpu',weights_only=True)
    stats=payload['stats']
    torch.backends.cudnn.deterministic=True
    net=model_for(False,stats)
    net.load_state_dict(payload['model'])
    net.eval()
    ids=np.array(read(T2/'protocol.json')['mf6_draw_indices'])
    with torch.no_grad(), np.load(WORK/'exp_ac/block_a_inputs/basis_20260926_lc12.npz') as basis:
        asgpu=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float32)
        b,vv=asgpu(basis['basis']).flatten(1),asgpu(basis['eigenvalues'])
        scale=.18*vv.clamp_min(1e-8).sqrt()/(vv.sum()+1e-8).sqrt()
        xm,xs=asgpu(stats['x_mean'])[:,None,None],asgpu(stats['x_std'])[:,None,None]
        ins=inputs[cid]
        other=(asgpu(ins['x_other'])-xm[1:])/xs[1:]
        fields,heads=[],[]
        for z in asgpu(v['z'][ids]).split(16):
            k=asgpu(ins['idw'])+((z*scale)@b).reshape(-1,150,150)
            x=torch.cat((((k-xm[0])/xs[0])[:,None],other.expand(len(z),-1,-1,-1)),dim=1)
            fields.append(k.cpu().numpy())
            heads.append((net(x)[:,0]*stats['head_std']+stats['head_mean']).cpu().numpy())
    np.savez(payload_folder/(tag+'.npz'),ids=ids,heads=np.concatenate(heads),lnK=np.concatenate(fields),lnK_mean=v['logk_mean'])
pending=[dict(model=model,case=cid,heads=nh,seed=seed) for model in names for cid in cases for nh in ((300,900) if extra else (0,300,900)) for seed in seeds]
expected=len(pending)
out,draws=[],[]
last=time.perf_counter()
with cf.ThreadPoolExecutor(max_workers=workers) as pool:
    while pending:
        for row in pending.copy():
            tag='{model}_{case}_{heads}_{seed}'.format(**row)
            pp=payload_folder/(tag+'.npz')
            if extra and not pp.exists():prepare_extra(row,tag)
            if not pp.exists(): raise FileNotFoundError(pp)
            result,each=process(pool,tag,row['case'])
            out.append(dict(**row,draws=64,**result))
            draws.extend([dict(**row,**z) for z in each])
            pending.remove(row)
            table(dest/'fits.csv',out)
            table(dest/'draws.csv',draws)
            note(len(out),tag,result['mf6_rmse'],result['disc_rmse'])
            last=time.perf_counter()
assert len(out)==expected and len(draws)==expected*64
note('replay done')
