"""Module 2 only. Matched 231-observation controls. No sweep or density jobs."""
from inversion import *
M = D/'m2'
def constant():
    net,st=start()
    mu=js('checks/design.json')['training_constant']
    assert round(mu,8)==.35413646
    prior=np.full((150,150),mu,dtype=np.float32)
    b=basis()
    src=npz(A/'basis_20260926_lc12.npz')
    fits={h:n.SVIFit(n.Target(net,st,231,h)) for h in (0,300)}
    for fit in fits.values():
        fit.t.set_data(inputs(50),prior,b,.18)
        n.timed(fit.t,lambda:fit.run(45,steps=3))
    out=[]
    for i in TEST:
        f=inputs(i)
        for rho,h in product((.18,1.),(0,300)):
            fit=fits[h]
            fit.t.set_data(f,prior,b,rho)
            check_sig(fit.t,231,h)
            assert fit.t.hi.numel()==h and len(fit.t.y)==231+h
            for seed in SEEDS:
                actual=seed+37*i+h
                dest=M/f'constant/constant_k231_h{h}_r{rho:.2f}_l12_a1.0_base_{i}_{seed}.npz'
                if not dest.is_file():
                    v,sec=n.timed(fit.t,lambda:fit.run(actual,draws=200,steps=500))
                    save(dest,**v,case_id=i,n_k=231,n_h=h,rho=rho,prior='constant',mu=mu,alpha=1.,lc=12,
                         epoch=144,sigma_k=.2,sigma_h=.3,fit_seed=actual,seconds=sec,steps=500,seed=seed)
                v=npz(dest);finite(v)
                assert [v[x].item() for x in ('case_id','fit_seed','rho','n_h','mu','steps','epoch','sigma_k','sigma_h')]==[i,actual,rho,h,mu,500,144,.2,.3]
                NR.check_draws(v,prior,rho,src['basis'],src['eigenvalues'])
                r=NR.labels(i,231,rho,h,seed)
                r.update(prior='constant',mu=mu,mode='base',origin='new',alpha=1.,fields=source(dest),
                         seconds=float(v['seconds']),loss_initial=float(v['loss_initial']),loss_final=float(v['loss_final']),**grid_metrics(f,v))
                out.append(r)
        note('constant',i,len(out),[round(x['seconds'],3) for x in out[-12:]])
        table(M/'constant_fits.csv',out)
    assert len(out)==len(set(x['fields'] for x in out))==180
    write(M/'constant.json',out)
    gpu_check()
if __name__=='__main__':constant()
