from inversion import *
G=D/'m3'
def run():
    net,st=start()
    m=js('checks/design.json')['training_constant']
    constant=np.full((150,150),m,dtype='f')
    sources={lc:npz(A/f'basis_20260926_lc{lc}.npz') for lc in [6,12,24]}
    bases={lc:basis(lc) for lc in sources}
    fits={}
    def estimate(i,nk,rho,nh,seed,mode='base',prior='idw',lc=12,alpha=1.):
        sig=.3 if mode=='base' else EFF
        actual=seed+37*i+nh
        mu=obs[f'idw_{nk}'] if prior=='idw' else constant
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
    results={k:[] for k in ('constant','density','nested','discrepancy','sensitivity')}
    for i in TEST:
        f=inputs(i)
        obs=npz(W/f'exp_nk/nk_inputs/input_{i:04d}.npz')
        for k in ['head_values','head_points']:obs[k]=f[k]
        for nk,rho,nh,seed in product(NK,RHOS,HEADS,SEEDS):
            results['nested'].append(estimate(i,nk,rho,nh,seed))
        for nh,seed in product(HEADS,SEEDS):
            results['discrepancy'].append(estimate(i,40,1.,nh,seed,mode='eff'))
        for rho,nh,seed in product(RHOS,HEADS,SEEDS):
            results['constant'].append(estimate(i,231,rho,nh,seed,prior='constant'))
        for nh in DENSITIES:
            results['density'].append(estimate(i,231,.18,nh,SEEDS[0]))
        if i in REPS:
            for name,rho,lc,alpha in GRID:
                for seed in SEEDS:
                    r=estimate(i,231,rho,300,seed,lc=lc,alpha=alpha)
                    results['sensitivity'].append(dict(setting=name,**r))
        note('sweep',i,{k:len(v) for k,v in results.items()},'GPU MiB',round(torch.cuda.max_memory_allocated()/2**20))
        for k,v in results.items():table(G/(k+'_fits.csv'),v)
    assert {k:len(v) for k,v in results.items()}==dict(constant=180,density=135,nested=540,discrepancy=90,sensitivity=90)
    assert len({r['fields'] for v in results.values() for r in v if r['origin']=='new'})==450+45+180+90+72
    for name,rows_ in zip(['pairs','per_case','by_seed','s8'],NR.aggregate(results['nested'])):
        table(G/f'nk_{name}.csv',rows_)
    write(G/'sweep.json',results)
    gpu_check()
@torch.no_grad()
def paired():
    net,st=start()
    b=basis()
    t=a.Target(net,st,300)
    metadata=[]
    for i,seed,nh,mode in product(REPS,SEEDS,[0,300,900],['base','eff']):
        f=inputs(i)
        p=original(i,nh,seed,mode)
        v=npz(p)
        t.set_data(f,f['idw'],b)
        z=a.cuda(v['z'])
        score=t.summarize(z)
        delta=max(float(abs(a.cpu(x)-v[k]).max()) for k,x in score.items())
        assert delta<5e-5,delta
        z64=z[DRAW_IDS]
        parts=[t.fields(batch) for batch in z64.split(16)]
        k,h=(a.cpu(torch.cat(l)).reshape(64,150,150) for l in zip(*parts))
        dest=G/f'draws/{mode}_{i}_h{nh}_{seed}.npz'
        save(dest,ids=DRAW_IDS,z=a.cpu(z64),lnK=k,heads=h,lnK_mean=v['logk_mean'],case=i,seed=seed,heads_n=nh,
             sigma=float(v['sigma']),fit_seed=int(v['fit_seed']))
        metadata.append(dict(case=i,seed=seed,heads=nh,mode=mode,fields=source(dest),fit=source(p),max_delta=delta))
        if mode=='eff' and not nh:
            old=npz(G/f'draws/base_{i}_h0_{seed}.npz')
            np.testing.assert_array_equal(k,old['lnK']);np.testing.assert_array_equal(h,old['heads'])
        note('64 draws',len(metadata),dest.stem,delta)
    table(G/'paired_sources.csv',metadata);write(G/'paired_sources.json',metadata)
if __name__=='__main__':{'run':run,'paired':paired}[sys.argv[1]]()
