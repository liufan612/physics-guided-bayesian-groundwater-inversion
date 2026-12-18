"""Nested K, constant prior, and one-factor trials. GPU graph shared per (nK, nH)."""
from sandbox import *
import numpy as np,torch
from itertools import product
def redirect(out):
    return [('OUT = HERE / "runs"','OUT = '+pathcode(out))]
def arrays(p):
    with np.load(p,allow_pickle=False) as z: return dict(z)
def head_cover(v,y):
    sd=v['head_sd'].astype(float)
    err=np.abs(v['head_mean'].astype(float)-y)
    return dict(head_sd=sd.mean(),head_cov_base=(err<=1.96*sd).mean(),
                head_cov_disc=(err<=1.96*np.hypot(sd,.48)).mean())
def main():
    n=load_local(N/'run_nk_density_sensitivity.py',redirect(C3))
    a=load_local(A/'run_block_a_coverage_and_sensitivity.py',redirect(C3))
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    net,stats=cuda_net()
    data=n.pilot.load_dataset_from_dir(DATA)
    cfg=n.pilot.Config(**rd(DATA/'config.json'))
    train=np.where(data['split']=='train')[0]
    assert len(train)==150 and set(range(165))-set(train)==set(n.IDS)
    mean=float(np.mean(data['logk'][train],dtype=np.float64))
    assert abs(mean-rd(A/'block_a_protocol.json')['train_mean'])<1.e-10
    constant=np.full((150,150),mean,'f')
    sources={lc:arrays(A/f'block_a_inputs/basis_20260926_lc{lc}.npz') for lc in (6,12,24)}
    basis={lc:(n.cuda(x['basis']).flatten(1),n.cuda(x['eigenvalues'])) for lc,x in sources.items()}
    for lc,x in sources.items(): assert x['seed']==n.OBS_SEED and x['length']==lc
    ins_all={}
    testi={(int(r['case']),int(r['heads']),int(r['seed'])):r for r in rows(T2/'dynamic_ramp_d48/fits.csv')}
    assert len(testi)==135 and rd(T2/'protocol.json')['selected']=='dynamic_ramp'
    for i in n.IDS:
        ins=n.archived_case(i,cfg,data)
        old=arrays(N/f'nk_inputs/input_{i:04d}.npz')
        for k in ins: np.testing.assert_array_equal(ins[k],old[k])
        ins_all[i]=ins
    for k in ('basis','eigenvalues'): np.testing.assert_array_equal(sources[12][k],arrays(N/'nk_inputs'/n.BASIS_FILE)[k])
    for d in (C3/'nk_fields',C3/'sensitivity_fields',C2/'constant_fields'):d.mkdir(exist_ok=True)
    fits={}
    def getfit(kind,i,nk,rho,nh,seed,lc=12,alpha=1.,prior='idw',setting='baseline',ref=None):
        ins=ins_all[i]
        mu=ins[f'idw_{nk}'] if prior=='idw' else constant
        actual=seed+37*i+nh
        if ref is not None:
            file=F/ref['fields']
            origin='nested'
        else:
            baseline=nk==231 and rho==.18 and prior=='idw' and lc==12 and alpha==1
            if baseline:
                src=testi[i,nh,seed]
                assert float(src['sigma_eff'])==SIG and int(src['fit_seed'])==actual
                file=C3/'nk_fields'/f'baseline_{i}_h{nh}_{seed}.npz'
                origin='baseline_refit'
            else:
                file={'nk':n.fit_path(i,nk,rho,nh,seed),
                      'constant':C2/f'constant_fields/{i}_{setting}_h{nh}_{seed}.npz',
                      'sensitivity':C3/f'sensitivity_fields/{i}_{setting}_{seed}.npz'}[kind]
                origin='new'
            if not file.exists():
                if (nk,nh) not in fits:
                    fits[nk,nh]=n.SVIFit(n.Target(net,stats,nk,nh))
                fit=fits[nk,nh]
                sm={**ins,'k_points':ins['k_points'][:nk],'k_values':ins['k_values'][:nk]}
                fit.t.set_data(sm,mu,basis[lc],rho,alpha)
                fit.t.sigma[nk:].fill_(SIG*alpha)
                np.testing.assert_array_equal(n.cpu(fit.t.sigma),np.r_[np.full(nk,.2*alpha),np.full(nh,SIG*alpha)].astype('f'))
                v,dt=n.timed(fit.t,lambda:fit.run(actual))
                n.save_npz(file,**v,case_id=i,n_k=nk,rho=rho,n_h=nh,prior=prior,lc=lc,alpha=alpha,epoch=178,
                           sigma_k=.2*alpha,sigma_h=SIG*alpha,fit_seed=actual,seconds=dt,steps=500)
        v=arrays(file)
        if origin!='nested':
            assert (int(v['epoch']),float(v['sigma_h']),int(v['steps']),str(v['prior']))==(178,SIG*alpha,500,prior)
            assert (int(v['case_id']),int(v['n_k']),int(v['n_h']),float(v['rho']),int(v['lc']))==(i,nk,nh,rho,lc)
        assert int(v['fit_seed'])==actual
        n.check_draws(v,mu,rho,sources[lc]['basis'],sources[lc]['eigenvalues'])
        out=n.labels(i,nk,rho,nh,seed)
        out.update(prior=prior,setting=setting,lc=lc,alpha=alpha,sigma_k=.20*alpha,sigma_h=SIG*alpha,
                   origin=origin,fields=os.path.relpath(file.resolve(),F).replace('\\','/'),seconds=float(v['seconds']),
                   loss_initial=float(v['loss_initial']),loss_final=float(v['loss_final']),**n.scores(ins,v),
                   **head_cover(v,ins['head_true']))
        if origin=='baseline_refit':
            for k in ('k_rmse','head_rmse','coverage95','qcoverage95','head_cov_base','head_cov_disc'):
                if abs(out[k]-float(src[k]))>1e-3:
                    note('Numerical difference from stored fit',i,seed,nh,k,out[k],src[k])
        return out
    all_nk,extra,const,sens=[],[],[],[]
    for i in n.IDS:
        for nk,rho,nh,seed in product(n.NK,n.RHOS,n.HEADS,n.SEEDS):
            all_nk.append(getfit('nk',i,nk,rho,nh,seed))
        for seed in n.SEEDS:extra.append(getfit('density',i,231,.18,900,seed))
        for rho,nh,seed in product(n.RHOS,n.HEADS,n.SEEDS):
            const.append(getfit('constant',i,231,rho,nh,seed,prior='train_constant',setting='constant018' if rho==.18 else 'constant100'))
        if i in n.REPS:
            for name,rho,lc,alpha in a.GRID:
                for seed in n.SEEDS:
                    ref=next((r for r in all_nk if r['case_id']==i and r['seed']==seed and r['rho']==rho and r['n_k_obs']==231 and r['n_head_obs']==300 and lc==12 and alpha==1.),None)
                    sens.append(getfit('sensitivity',i,231,rho,300,seed,lc,alpha,setting=name,ref=ref))
        note('nk',len(all_nk),'constant',len(const),'sensitivity',len(sens))
        for path,rec in [(C3/'nk_fits.csv',all_nk),(C3/'sensitivity_fits.csv',sens),(C2/'constant_fits.csv',const)]:
            table(path,rec)
    density=[x for x in all_nk if x['origin']=='baseline_refit']+extra
    table(C3/'idw_density_fits.csv',density)
    for stem,recs in zip(('pairs','per_case','by_seed','sensitivity_table'),n.aggregate(all_nk)):table(C3/f'nk_{stem}.csv',recs)
    assert (len(all_nk),len(density),len(sens),len(const))==(540,135,90,180)
    assert len({r['fields'] for r in all_nk+const+sens+extra})==837
    save(C3/'protocol.json',dict(epoch=178,checkpoint=CK,training_mean=mean,constant_f32=float(constant[0,0]),sigma=SIG,
         sigma_k=.2,alpha_rule='multiply both likelihood SDs after quadrature; predictive discrepancy fixed at 0.48 m',
         nk=[40,100,231],nh=[0,300],rho=n.RHOS,seeds=n.SEEDS,grid=a.GRID,steps=500,lr=.035,draws=200,
         nk_fits=540,nk_baseline_refits=90,nk_other=450,sensitivity=90,sensitivity_shared_with_nk=18,constant=180,
         refit_density=135,inputs=A/'block_a_inputs',nk_inputs_verified=N/'nk_inputs',peak_MiB=torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()