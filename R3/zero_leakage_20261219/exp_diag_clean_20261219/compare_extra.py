"""Independent clean comparator runs on the Table 2 layout. No archived learned priors or surrogate weights."""
from inverse_clean import *
from pyro.infer import Trace_ELBO
from pyro.infer.autoguide.initialization import init_to_feasible
import torch.nn as nn, torch.nn.functional as F
import math
VROOT=W/'exp_vidgp_picd'
sys.path.insert(0,str(KL))
from network import known,build
def load_v(sig):
    path=VROOT/'run_vidgp_and_picd_benchmarks.py'
    text=read(path)
    # Change only the scalar head SD in each objective.
    for original in ['self.hi), .30).to_event(1)','[hi] - hv) / .3).square()']:
        assert text.count(original)==1
        text=text.replace(original,original.replace('.30','SIG').replace('.3','SIG'))
    tree=ast.parse(text)
    names='gpu cpu timer ConvVAE load_vae obs_tensors DeepPrior impose_bc HeadDecoder residual k_field CoupledFit'.split()
    tree.body=[q for q in tree.body if isinstance(q,(ast.FunctionDef,ast.ClassDef)) and q.name in names]
    assert len(tree.body)==len(names)
    env=dict(**globals());env.update(pilot=m,SIG=sig,CFG=cfg)
    exec(compile(tree,str(path),'exec'),env)
    return types.SimpleNamespace(**{key:env[key] for key in names})
def compare():
    checkpoint=torch.load(KL/'kldnn.pt',map_location='cpu',weights_only=True)
    assert checkpoint['ids']==TRAIN
    rec=checkpoint['record'];kn=build(rec,rec['config'])
    kn.load_state_dict(checkpoint['weights']);kn.eval().requires_grad_(False)
    pp={k:v.cuda() for k,v in checkpoint['projectors'].items()}
    kl=definitions(KL/'inverse.py',['cuda','RandomizedMAP'],dict(NS=40,LR=.04,known=known))
    base,lam=getbase(True);basis=base,.18*lam.clamp_min(1e-8).sqrt()/(lam.sum()+1e-8).sqrt()
    net,st=network('forward',150)
    best=js(VROOT/'picd_tuning.json')['selected']
    lr=js(VROOT/'vi_tuning.json')['selected_lr']
    recordlist=[]
    for mode,sig in [('base',.3),('eff',js('frozen.json')['sigma_eff'])]:
        v=load_v(sig);vae,vc=v.load_vae(str(VROOT/'convvae'))
        assert vc['train_ids']==TRAIN and vc['epochs']==300 and lr==.025
        kr=None;pi=None
        for cid in REPS:
            ins=case(cid,True)
            obs={k:ins[k] for k in ['idw','k_points','head_points','k_values','head_values']}
            obs.update(other=ins['x_other'],mu=ins['learned'])
            for method,offset in [('kldnn',300000),('vidgp',500000),('picd',600000)]:
                actual=SEEDS[0]+37*cid+300+offset+400000
                code=f'extra_150_{method}_{mode}_300_{cid}_{SEEDS[0]}'
                path=FIT/(code+'.npz')
                if path.exists():
                    val=npz(path);sec=float(val['seconds'])
                    assert int(val['fit_seed'])==actual and float(val['sigma'])==sig
                elif method=='kldnn':
                    if kr is None:kr=kl.RandomizedMAP(kn,pp,obs,basis)
                    kr.set_case(obs,basis);kr.sigma[231:].fill_(sig)
                    val,sec=kr.solve(actual)
                    assert (val['cost_initial']>val['cost_final']).all()
                elif method=='vidgp':
                    val=v.DeepPrior(vae,vc,net,st,obs).optimize(actual,lr,steps=750)
                    sec=val.pop('seconds');assert val.pop('fit_seed')==actual
                else:
                    if pi is None:pi=v.CoupledFit(obs,basis,best['filters'])
                    val=pi.optimize(obs,basis,actual,best['weight'],warm=200,joint=1300)
                    sec=val.pop('seconds');assert val.pop('fit_seed')==actual
                    tmp=path.with_suffix('.working.npz')
                    np.savez(tmp,**val,seconds=sec,fit_seed=actual,sigma=sig,case_id=cid)
                    tmp.replace(path)
                if method!='picd':
                    row=record('extra',150,method,mode,300,cid,SEEDS[0],actual,ins,val,sec)
                else:
                    row=dict.fromkeys(recordlist[0])
                    row.update(code=code,layout='extra',n_train=None,method=method,mode=mode,heads=300,case=cid,seed=SEEDS[0],fit_seed=actual,sigma=sig,draws=0,seconds=sec)
                    row['k_rmse'],row['k_r2']=metrics(ins['true'],val['logk_mean'])
                    row['head_rmse'],row['head_r2']=metrics(ins['head_true'],val['head_mean'])
                recordlist.append(row);table('extra.csv',recordlist);note(code,row['k_rmse'],sec)
        del pi,kr;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':compare()

