from m1 import *
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.infer.autoguide import AutoDiagonalNormal, AutoMultivariateNormal
from pyro.infer.autoguide.initialization import init_to_value
from pyro.optim import ClippedAdam
from run_mf6_pilot_experiments import field_metrics
moments=defs(REL/'scripts/run_r1_5_guide_diagnosis.py','moments',globals()).moments
DEST=M1/'guides'
def task(net,st,i,fig,prior):
    f=inputs(i,fig)
    base=npz((FIG if fig else A)/f'basis_{SEED if fig else 20260926}_lc12.npz')
    x=np.concatenate((f['true'][None],f['x_other']))
    if not fig:
        old=npz(R/f'WR_article_final_20260826/R1_1_revision_20260926/guide_diagnosis/case{i}_inputs.npz')
        for k,v in [('k_points',f['k_points']),('head_points',f['head_points'][:300]),('prior',f['idw']),('truth_logk',f['true']),('truth_head',f['head_true'])]:
            np.testing.assert_array_equal(old[k],v)
        for k in ['basis','eigenvalues']:np.testing.assert_allclose(base[k],old[k],atol=2e-6,rtol=2e-6)
        base=old
    return bm.SharedPosteriorTarget(net,x,f[prior],f['true'],f['head_true'],f['k_points'],f['head_points'][:300],st,torch.from_numpy(base['basis']),torch.from_numpy(base['eigenvalues']),64,.18,.2,.3,DEV)
def exact(t):
    a=(t.basis*t.coefficient_scale[:,None,None]).reshape(64,-1).T
    k=a[t.k_rows*150+t.k_cols].double()
    delta=(t.k_observed-t.prior_mean[t.k_rows,t.k_cols]).double()
    p=torch.eye(64,device=DEV,dtype=torch.float64)+k.T@k/.20**2
    return torch.linalg.solve(p,k.T@delta/.20**2).float(),torch.linalg.inv(p).float(),torch.diag(1/p.diag()).float()
def make_guide(t,heads,family):
    def model():
        z=pyro.sample('z',dist.Normal(torch.zeros(64,device=DEV),torch.ones(64,device=DEV)).to_event(1))
        if heads:k,h=t.forward_from_z(z)
        else:k=t.logk_from_z(z)
        pyro.sample('k_obs',dist.Normal(k[t.k_rows,t.k_cols],.20).to_event(1),obs=t.k_observed)
        if heads:pyro.sample('h_obs',dist.Normal(h[t.h_rows,t.h_cols],.30).to_event(1),obs=t.h_observed)
    cls=AutoDiagonalNormal if family=='diagonal' else AutoMultivariateNormal
    guide=cls(model,init_loc_fn=init_to_value(values={'z':torch.zeros(64,device=DEV)}),init_scale=.1)
    return model,guide
def fit(t,seed,heads,family,details,out):
    if not heads:em,ec,ed=exact(t)
    pyro.clear_param_store();pyro.set_rng_seed(seed)
    model,guide=make_guide(t,heads,family)
    opt=ClippedAdam({'lr':.035,'lrd':.1**(1/1500),'clip_norm':10.})
    svi=SVI(model,guide,opt,Trace_ELBO())
    losses=[];stats=[]
    torch.cuda.synchronize();start=time.perf_counter()
    for step in range(1,1501):
        loss=float(svi.step())
        assert math.isfinite(loss)
        losses.append(loss)
        if step%500==0:
            with torch.no_grad():
                q=guide.get_posterior();mu=q.mean.detach()
                cov=torch.diag(q.variance) if family=='diagonal' else q.covariance_matrix.detach()
                row,mean,sd=moments(t,mu,cov)
                row.update(**details,step=step,seconds=time.perf_counter()-start,loss_last100_mean=float(np.mean(losses[-100:])))
                if not heads:
                    ref=ed if family=='diagonal' else ec
                    row.update(cov_relative_error=float(torch.linalg.norm(cov-ref)/torch.linalg.norm(ref)),mean_rmse_to_exact=float((mu-em).square().mean().sqrt()))
                stats.append(row)
    with torch.no_grad():
        torch.manual_seed(seed+12345)
        z=q.sample((256,)).cpu().numpy()
        parts=[]
        def hook(_,a,h):parts.append((h[:,0]*t.head_std+t.head_mean).cpu().numpy())
        handle=t.surrogate.register_forward_hook(hook)
        try:hmean,count=t.predict_heads(z,batch_size=8)
        finally:handle.remove()
        hs=np.concatenate(parts)
        assert count==len(hs)==256
        ht=t.head_true.cpu().numpy();kt=t.logk_true.cpu().numpy()
        hsd=hs.std(0);lo,hi=np.quantile(hs,[.025,.975],axis=0)
        row.update(head_rmse_m=metrics(ht,hmean)[0],head_r2=metrics(ht,hmean)[1],head_sd=float(hsd.mean()),
                   head_qcoverage=float(((lo<=ht)&(ht<=hi)).mean()),head_gcoverage=float((np.abs(hmean-ht)<=1.96*hsd).mean()))
        km,ks=(x.cpu().numpy().reshape(150,150) for x in (mean,sd))
        save(out,mu=mu.cpu().numpy(),covariance=cov.cpu().numpy(),z=z,logk_mean=km,logk_sd=ks,logk_error=km-kt,
             head_mean=hmean,head_sd=hsd,head_error=hmean-ht,head_q025=lo,head_q975=hi,losses=losses)
    write(out.with_suffix('.json'),stats)
    return stats
def main():
    torch.set_num_threads(4)
    gpu_check()
    net,st=network();results=[]
    for i in REPS:
        for fig,prior in [(False,'idw'),(True,'learned'),(True,'idw')]:
            t=task(net,st,i,fig,prior)
            layout='table2' if fig else 'common'
            for seed in [11,22,33]:
                for heads in ([300] if fig else [0,300]):
                    for family in ['diagonal','fullrank']:
                        out=DEST/f'{layout}_{prior}_{i}_h{heads}_{seed}_{family}.npz'
                        details=dict(case=i,layout=layout,prior=prior,heads=heads,seed=seed,guide=family,fields=out.relative_to(D).as_posix())
                        key=out.with_suffix('.json')
                        r=js(key) if key.exists() else fit(t,seed,heads,family,details,out)
                        assert len(r)==3 and all(r[-1][k]==v for k,v in details.items())
                        results.extend(r);table(M1/'guide_fits.csv',results)
                        note(len(results)//3,out.stem,r[-1]['coverage95_fraction'],r[-1]['seconds'])
        gpu_check()
    assert len(results)==72*3
    write(M1/'guide_fits.json',results)
if __name__=='__main__':
    if sys.argv[1:]==['--batched']:
        from guide_batch import run_batched
        run_batched()
    elif sys.argv[1:]==['--cpu-k-only']:
        from guide_batch import cpu_control
        cpu_control()
    else:
        main()
