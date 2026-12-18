"""R3 A1 replay with variable head sigma and unchanged K sigma. Also exports paired MF6 input draws."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
ac=WORK/'exp_ac'
sys.path.insert(0,str(ac))
import run_block_a_coverage_and_sensitivity as a
import numpy as np, torch, math, gc
sys.path.insert(0,str(HERE/T1.name))
from train_utils import model_for
torch.set_num_threads(2)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
assert torch.cuda.is_available(), 'CUDA is required'
inputs=ac/'block_a_inputs'
basis0=np.load(inputs/'basis_20260926_lc12.npz')
basis=a.cuda(basis0['basis']).flatten(1),a.cuda(basis0['eigenvalues'])
assert int(basis0['seed'])==a.OBS_SEED and int(basis0['length'])==12
obs=[dict(np.load(inputs/f'input_{cid:04d}.npz')) for cid in a.IDS]
data=a.pilot.load_dataset_from_dir(DATA)
for j,ins in enumerate(obs):
    cid=a.IDS[j]
    assert int(ins['case_id'])==cid
    for k,x in [('head_true',data['head'][cid]),('true',data['logk'][cid]),('x_other',data['x'][cid,1:])]:
        np.testing.assert_array_equal(ins[k],x)
    rng=np.random.default_rng(a.OBS_SEED+j*1009)
    cfg=a.pilot.Config(**read(DATA/'config.json'))
    for field,n in [('k',231),('head',900)]:
        pts=a.pilot.choose_obs(cfg,rng,n)
        np.testing.assert_array_equal(ins[field+'_points'],pts)
        np.testing.assert_array_equal(ins[field+'_values'],ins['true' if field=='k' else 'head_true'][tuple(pts.T)])
    np.testing.assert_allclose(ins['idw'],a.pilot.idw_interpolate(ins['k_points'],ins['k_values'],cfg),atol=1e-6)
del data
archrows={(int(r['case_id']),int(r['seed']),int(r['n_head_obs'])):r for r in rows(ac/'block_a_fits.csv') if r['block']=='A1' and r['method']=='joint'}
sel=selection()
models={'epoch96':DATA/'checkpoints/mf6_pilot_unet.pt',sel:checkpoint(sel)/'best_composite.pt','hard_dynamic_ramp':checkpoint('hard_dynamic_ramp')/'best_composite.pt'}
replay=T1/'replay_inputs'
replay.mkdir(exist_ok=True)
draw_ids=np.sort(np.random.default_rng(20260625+576).choice(200,64,replace=False))
write(T2/'protocol.json',dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,pyro=a.pyro.__version__,
    cuda=torch.version.cuda,seeds=a.SEEDS,ids=a.IDS,steps=a.STEPS,draws=a.DRAWS,rank=a.RANK,discrepancies_m=[0,.48,.65],sigma_h=.3,sigma_lnK=.2,
    basis='exp_ac/block_a_inputs/basis_20260926_lc12.npz',n_k=231,prior='IDW',rho=.18,selected=sel,mf6_draw_indices=draw_ids.tolist()))
def cname(name,disc):
    return f'{name}_d{round(100*disc):02d}'
def load(name):
    payload=torch.load(models[name],map_location='cpu',weights_only=True)
    if name!='epoch96':
        assert payload['epoch']>=101 and payload['factor']==1
    hard=payload.get('hard',False)
    net=model_for(hard,payload['stats'])
    (net.core if hard else net).load_state_dict(payload['model'])
    net.eval().requires_grad_(False)
    return net,payload['stats']
@torch.no_grad()
def export(fit,values,tag):
    dest=replay/(tag+'.npz')
    z=a.cuda(values['z'][draw_ids])
    parts=[fit.t.fields(chunk) for chunk in z.split(16)]
    k,h=(torch.cat(p).cpu().numpy().reshape(-1,150,150) for p in zip(*parts))
    tmp=dest.with_suffix('.writing.npz')
    np.savez(tmp,ids=draw_ids,lnK=k,heads=h,lnK_mean=values['logk_mean'])
    tmp.replace(dest)
def run(name,discs):
    note(name,discs)
    net,stats=load(name)
    fits={n:a.SVIFit(a.Target(net,stats,n)) for n in (0,300,900)}
    for disc in discs:
        key=cname(name,disc)
        dest=T2/key if disc else T1/key
        dest.mkdir(exist_ok=True)
        recs=[]
        sigma=math.hypot(.30,disc)
        start=time.perf_counter()
        for ins in sorted(obs,key=lambda ins:int(ins['case_id']) not in a.REPS):
            cid=int(ins['case_id'])
            for nh in (0,300,900):
                fit=fits[nh]
                fit.t.set_data(ins,ins['idw'],basis)
                fit.t.sigma[231:].fill_(sigma)
                assert torch.all(fit.t.sigma[:231]==.20)
                for seed in a.SEEDS:
                    code=f'{cid}_{nh}_{seed}'
                    actual=seed+cid*37+nh
                    shared=bool(nh==0 and disc)
                    saved=(T1/cname(name,0) if shared else dest)/(code+'.npz')
                    if shared or ('--resume' in sys.argv and saved.exists()):
                        with np.load(saved) as d:
                            assert int(d['fit_seed'])==actual and float(d['disc'])==(0 if shared else disc)
                            v=dict(d)
                        sec=float(v['seconds'])
                    else:
                        v,sec=a.timed(fit.t,lambda:fit.run(actual))
                        np.savez(saved,**v,fit_seed=actual,seconds=sec,disc=disc)
                    assert v['z'].shape==(200,64)
                    if disc==0 and cid in a.REPS:
                        tag=name+'_'+code
                        if not ('--resume' in sys.argv and (replay/(tag+'.npz')).exists()):
                            export(fit,v,tag)
                    score=a.scores(ins,v)
                    if name=='epoch96' and disc==0:
                        ref=archrows[cid,seed,nh]
                        delta={k:abs(score[k]-float(ref[k])) for k in ['k_rmse','head_rmse','coverage95']}
                        if max(delta.values()) >= .001:
                            note("Difference from stored fit",code,delta)
                    err=np.abs(v['head_mean'].astype(float)-ins['head_true'])
                    spread=v['head_sd'].astype(float)
                    def cov(s): return float(np.mean(err<=1.96*np.hypot(spread,s)))
                    recs.append(dict(model=name,sigma_disc=disc,sigma_eff=sigma,case=cid,seed=seed,heads=nh,
                                    fit_seed=actual,reused_zero=int(shared),**score,head_cov_base=cov(0),head_cov_disc=cov(disc),
                                    head_cov_obs=cov(sigma),head_sd=float(spread.mean()),loss_final=float(v['loss_final']),
                                    file=saved.relative_to(BASE).as_posix()))
            note(key,cid,len(recs),round(time.perf_counter()-start,1))
            table(dest/'fits.csv',recs)
        assert len(recs)==135
        if name=='epoch96' and disc==0:
            check={key:max(abs(r[key]-float(archrows[r['case'],r['seed'],r['heads']][key])) for r in recs) for key in ('k_rmse','head_rmse','coverage95','k_sd')}
            write(T1/'baseline_check.json',check)
            note('max abs diff vs R3 A1',check)
    del fits,net
if __name__=='__main__':
    for name,ds in [('epoch96',[0]),(sel,[0]),('hard_dynamic_ramp',[0]),('epoch96',[.48,.65]),(sel,[.48,.65])]:
        run(name,ds)
        gc.collect()
        torch.cuda.empty_cache()
    note('synthetic done')
