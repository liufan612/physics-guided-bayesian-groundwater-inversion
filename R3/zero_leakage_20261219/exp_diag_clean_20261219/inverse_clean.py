"""Run only after the four fits and fixed test evaluation. Reuse computation, never project launchers."""
from evaluate import *
import pyro, pyro.distributions as dist
from pyro.infer.autoguide import AutoDiagonalNormal
from pyro.infer.autoguide.initialization import init_to_median
import ast,types,inspect,gc
from time import perf_counter
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
DEVICE=torch.device('cuda:0')
STEPS,DRAWS,RANK=500,200,64
N_ENS,N_ASSIM,N_MAP=200,4,40
FIT=D/'fits';FIT.mkdir(exist_ok=True)
def definitions(p,names,more=None):
    tree=ast.parse(read(p));tree.body=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert {q.name for q in tree.body}==set(names)
    env={**globals(),**(more or {})}
    exec(compile(tree,str(p),'exec'),env)
    return types.SimpleNamespace(**{k:env[k] for k in names})
names='cuda cpu Target capture_step reset_adam SVIFit timed field_scores scores'.split()
aa=definitions(AC/'run_block_a_coverage_and_sensitivity.py',names)
cc=definitions(AC/'run_block_c_modern_baselines.py',names+['es_mda','RandomizedMAP','es_audit'])
def getbase(fig):
    seed=SEED if fig else 20260926
    src=FIG if fig else AC/'block_a_inputs'
    z=npz(src/f'basis_{seed}_lc12.npz')
    assert int(z['seed'])==seed and float(z['length'])==12 and z['basis'].shape==(64,150,150)
    return aa.cuda(z['basis']).flatten(1),aa.cuda(z['eigenvalues'])
def case(cid,fig):
    ins=npz((FIG if fig else AC/'block_a_inputs')/f'input_{cid:04d}.npz')
    if fig:
        p=npz('prior_predictions150.npz')
        assert list(p['table2_ids'])==list(REPS)
        ins['learned']=p['table2'][REPS.index(cid)]
    return ins
def record(layout,n,method,mode,nh,cid,seed,actual,ins,v,sec):
    disc=0. if mode=='base' else js('frozen.json')['sigma_disc_val']
    sig=float(np.hypot(.30,disc))
    score=aa.scores(ins,v)
    err=np.abs(v['head_mean'].astype(float)-ins['head_true'])
    sd=v['head_sd'].astype(float)
    def cov(s):return float(np.mean(err<=1.96*np.hypot(sd,s)))
    code=f'{layout}_{n}_{method}_{mode}_{nh}_{cid}_{seed}'
    row=dict(code=code,layout=layout,n_train=n,method=method,mode=mode,heads=nh,case=cid,seed=seed,fit_seed=actual,
        disc=disc,sigma=sig,draws=len(v['z']) if 'z' in v else len(v['k_draws']),**score,head_cov=cov(0),
        head_disc_cov=cov(disc),head_obs_cov=cov(sig),head_val_disc_cov=cov(js('frozen.json')['sigma_disc_val']),
        seconds=sec)
    assert np.isfinite([x for x in row.values() if not isinstance(x,str)]).all()
    p=FIT/(code+'.npz')
    if not p.exists():
        tmp=p.with_suffix('.working.npz')
        np.savez(tmp,**v,seconds=sec,fit_seed=actual,sigma=sig,case_id=cid)
        tmp.replace(p)
    return row
def load_or_fit(code,actual,sig,fn):
    path=FIT/(code+'.npz')
    if path.exists():
        v=npz(path)
        assert int(v['fit_seed'])==actual and float(v['sigma'])==sig
        return v,float(v['seconds'])
    return fn()
def idw(n,mode):
    sig=.3 if mode=='base' else js('frozen.json')['sigma_eff']
    net,st=network('forward',n)
    basis=getbase(False)
    fits={h:aa.SVIFit(aa.Target(net,st,h)) for h in ([0,300,900] if n==150 else [300])}
    records=[];t0=time.monotonic()
    for cid in sorted(TEST,key=lambda i:i not in REPS):
        ins=case(cid,False)
        for nh,fit in fits.items():
            fit.t.set_data(ins,ins['idw'],basis)
            fit.t.sigma[231:].fill_(sig)
            assert torch.all(fit.t.sigma[:231]==.20)
            for seed in SEEDS:
                actual=seed+37*cid+nh
                code=f'idw_{n}_svi_{mode}_{nh}_{cid}_{seed}'
                if not nh and mode=='eff':
                    v=npz(FIT/(code.replace('_eff_','_base_')+'.npz'))
                    assert int(v['fit_seed'])==actual
                    for key in ('seconds','fit_seed','sigma','case_id'):v.pop(key)
                    sec=0.
                else:
                    v,sec=load_or_fit(code,actual,sig,lambda:aa.timed(fit.t,lambda:fit.run(actual)))
                assert v['z'].shape==(200,64)
                records.append(record('idw',n,'svi',mode,nh,cid,seed,actual,ins,v,sec))
        note('idw',n,mode,cid,len(records),round(time.monotonic()-t0,1))
        table(f'idw{n}_{mode}.csv',records)
    assert len(records)==(135 if n==150 else 45)
def original20():
    src=inspect.getsource(m.run_svi_inversion)
    key='"logk_std": logk_std_post,'
    assert src.count(key)==1
    env=vars(m).copy()
    exec(src.replace(key,key+'''
        "logk_sd":logk_std_post,"head_sd":head_samples.std(axis=0),
        "k_draws":logk_samples,"h_draws":head_samples,
        "q025":np.quantile(logk_samples,.025,axis=0),"q975":np.quantile(logk_samples,.975,axis=0),'''),env)
    return env['run_svi_inversion']
def table2():
    net,st=network('forward',150);basis=getbase(True)
    t=cc.Target(net,st,300);rm=cc.RandomizedMAP(t)
    ty=original20();data=subset(TEST)
    config=m.make_config('journal_highcontrast_train')
    config.svi_steps=500;config.posterior_samples=20;config.kl_rank=64;config.residual_scale=.18;config.seed=SEED;config.logk_noise=.2
    records=[];checks=[]
    for mode,sig in [('base',.30),('eff',js('frozen.json')['sigma_eff'])]:
        config.head_noise=sig
        for cid in REPS:
            ins=case(cid,True);mu=ins['learned']
            t.set_data(ins,mu,basis);t.sigma[231:].fill_(sig)
            for method,offset in [('joint_svi',0),('es_mda',200000),('randomized_map',300000)]:
                actual=SEED+10*cid+231+300+1 if not offset else SEEDS[0]+37*cid+300+offset+400000
                code=f'table2_150_{method}_{mode}_300_{cid}_{SEEDS[0]}'
                def solve():
                    if not offset:
                        start=perf_counter()
                        v=ty(net,data['x'][cid],ins['true'],mu,ins['head_true'],ins['head_points'],ins['k_points'],config,st,basis[0].view(64,150,150),basis[1],DEVICE,actual,True)
                        return v,perf_counter()-start
                    return cc.timed(t,lambda:cc.es_mda(t,actual) if method=='es_mda' else rm.run(actual))
                note('begin',code)
                v,sec=load_or_fit(code,actual,sig,solve)
                audit={}
                if not offset:
                    assert v['k_draws'].shape==(20,150,150)
                    np.testing.assert_array_equal(v['logk_mean'],v['k_draws'].mean(0))
                elif method=='es_mda':
                    audit['gain_error']=cc.es_audit(v,cc.cpu(t.y).astype(float),cc.cpu(t.sigma).astype(float))
                else:
                    assert v['z'].shape==(40,64)
                    audit['members_improved']=int((v['cost_final']<v['cost_initial']).sum())
                    assert audit['members_improved']==40
                records.append(record('table2',150,method,mode,300,cid,SEEDS[0],actual,ins,v,sec))
                checks.append(dict(code=code,**audit));write('table2_checks.json',checks)
                note(code,sec,records[-1]['k_rmse'])
                table('table2.csv',records)
if __name__=='__main__':
    assert js('evaluation.json')['verified_layouts']
    note('GPU',torch.cuda.get_device_name(),'pyro',pyro.__version__)
    for n in [150,120]:
        for mode in ['base','eff']:
            idw(n,mode);gc.collect();torch.cuda.empty_cache()
    table2()
    note('primary inversions complete')

