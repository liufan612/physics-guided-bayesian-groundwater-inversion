"""Chunk 3B. Module 3 only, based on sweep.py. Shared fits point to one NPZ."""
from inversion import *
G=D/'m3'
def run():
    net,st=start()
    assert js('checks/design.json')['nested_nk_verified']
    assert [list(x) for x in GRID]==js('checks/design.json')['grid']
    assert (STEPS,DRAWS,RANK,SEEDS)==(500,200,64,(20260927,20260928,20260929))
    sources={lc:npz(A/f'basis_20260926_lc{lc}.npz') for lc in [6,12,24]}
    bases={lc:basis(lc) for lc in sources}
    fits={}
    def estimate(i,nk,rho,nh,seed,mode='base',prior='idw',lc=12,alpha=1.):
        sig=.3 if mode=='base' else EFF
        actual=seed+37*i+nh
        assert prior=='idw'
        mu=obs[f'idw_{nk}']
        if prior=='idw' and nk==231 and rho==.18 and nh in (0,300,900) and lc==12 and alpha==1.:
            origin='frozen'
            p=original(i,nh,seed,mode)
        else:
            origin='new'
            filemode=mode if nh else 'base'
            if mode=='eff' and not nh:origin='same_K_only'
            p=G/f'fits/{prior}_k{nk}_h{nh}_r{rho:.2f}_l{lc}_a{alpha:.1f}_{filemode}_{i}_{seed}.npz'
            if not p.exists():
                if (nk,nh) not in fits:fits[nk,nh]=n.SVIFit(n.Target(net,st,nk,nh))
                fit=fits[nk,nh]
                sm={**obs,'k_points':obs['k_points'][:nk],'k_values':obs['k_values'][:nk]}
                fit.t.set_data(sm,mu,bases[lc],rho,alpha)
                fit.t.sigma[nk:].fill_(sig*alpha)
                check_sig(fit.t,nk,nh,sig,alpha)
                np.testing.assert_array_equal(n.cpu(fit.t.y),np.r_[sm['k_values'],sm['head_values'][:nh]])
                v,sec=n.timed(fit.t,lambda:fit.run(actual))
                save(p,**v,case_id=i,n_k=nk,rho=rho,n_h=nh,prior=prior,lc=lc,alpha=alpha,epoch=144,
                     sigma_k=.2*alpha,sigma_h=sig*alpha,fit_seed=actual,seconds=sec,steps=500)
        v=npz(p);finite(v)
        assert int(v['case_id'])==i and int(v['fit_seed'])==actual
        if origin!='frozen':
            assert int(v['n_k'])==nk and int(v['n_h'])==nh and float(v['rho'])==rho and int(v['lc'])==lc and float(v['alpha'])==alpha
            assert (int(v['epoch']),int(v['steps']),str(v['prior']))==(144,500,prior)
            assert float(v['sigma_k'])==.2*alpha and (not nh or float(v['sigma_h'])==sig*alpha)
        else:assert float(v['sigma'])==sig
        NR.check_draws(v,mu,rho,sources[lc]['basis'],sources[lc]['eigenvalues'])
        r=NR.labels(i,nk,rho,nh,seed)
        r.update(prior=prior,lc=lc,alpha=alpha,sigma_k=.2*alpha,sigma_h=sig*alpha,mode=mode,origin=origin,
                 fields=source(p),seconds=float(v['seconds']),loss_initial=float(v['loss_initial']),loss_final=float(v['loss_final']),**grid_metrics(obs,v))
        return r
    results={k:[] for k in ('density','nested','discrepancy','sensitivity')}
    for i in TEST:
        f=inputs(i)
        obs=npz(W/f'exp_nk/nk_inputs/input_{i:04d}.npz')
        for k in ['head_values','head_points']:
            np.testing.assert_array_equal(obs[k],f[k][:300])
            obs[k]=f[k]
        np.testing.assert_array_equal(obs['idw_231'],f['idw'])
        for k in ('true','head_true','x_other','k_points','k_values'):np.testing.assert_array_equal(obs[k],f[k])
        note('case start',i)
        for nk,rho,nh,seed in product(NK,RHOS,HEADS,SEEDS):
            results['nested'].append(estimate(i,nk,rho,nh,seed))
        for nh,seed in product(HEADS,SEEDS):
            results['discrepancy'].append(estimate(i,40,1.,nh,seed,mode='eff'))
        for nh in DENSITIES:
            results['density'].append(estimate(i,231,.18,nh,SEEDS[0]))
        if i in REPS:
            for name,rho,lc,alpha in GRID:
                for seed in SEEDS:
                    r=estimate(i,231,rho,300,seed,lc=lc,alpha=alpha)
                    results['sensitivity'].append(dict(setting=name,**r))
        note('sweep',i,{k:len(v) for k,v in results.items()},'GPU MiB',round(torch.cuda.max_memory_allocated()/2**20))
        for k,v in results.items():table(G/(k+'_fits.csv'),v)
    assert {k:len(v) for k,v in results.items()}==dict(density=135,nested=540,discrepancy=90,sensitivity=90)
    assert len({r['fields'] for v in results.values() for r in v if r['origin']=='new'})==450+45+90+72
    for name,rows_ in zip(['pairs','per_case','by_seed','s8'],NR.aggregate(results['nested'])):
        table(G/f'nk_{name}.csv',rows_)
    write(G/'sweep.json',results)
    gpu_check()
if __name__=='__main__':run()
