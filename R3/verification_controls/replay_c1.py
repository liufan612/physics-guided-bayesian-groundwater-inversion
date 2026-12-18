"""5,000 matched posterior draws. Epoch-178 replay and spread/error diagnostics."""
from sandbox import *
import numpy as np,torch,run_svi_mcmc_benchmark as bm
def spread(mu,sd,y):
    e=np.abs(mu.astype('f8')-y).ravel()
    s=sd.astype('f8').ravel()
    a=s>=np.quantile(s,.9)
    b=e>=np.quantile(e,.9)
    return dict(r=float(np.corrcoef(e,s)[0,1]),sd_cv=s.std()/s.mean(),error_cv=e.std()/e.mean(),
                jaccard=(a&b).sum()/(a|b).sum(),n_sd=int(a.sum()),n_abs_error=int(b.sum()),
                intersection=int((a&b).sum()),union=int((a|b).sum()))
def propagate(b,t,z):
    dev=t.device
    with torch.inference_mode():
        torch.cuda.synchronize()
        t0=time.perf_counter()
        heads=torch.empty((5000,22500),device=dev)
        cursor=0
        def collect(_,inputs,out):
            nonlocal cursor
            raw=out[:,0]*t.head_std+t.head_mean
            heads[cursor:cursor+len(raw)]=raw.flatten(1)
            cursor+=len(raw)
        handle=t.surrogate.register_forward_hook(collect)
        try: reduced,count=t.predict_heads(z,batch_size=4)
        finally: handle.remove()
        torch.cuda.synchronize()
        t1=time.perf_counter()
        assert cursor==count==5000
        coeff=torch.from_numpy(z).to(dev)*t.coefficient_scale
        k0=t.prior_mean.flatten()
        basis=t.basis.flatten(1)
        km=b.draw_maps(count,lambda sl: k0[sl]+coeff@basis[:,sl],dev)
        hm=b.draw_maps(count,lambda sl: heads[:,sl],dev)
        torch.cuda.synchronize()
        t2=time.perf_counter()
        np.testing.assert_allclose(hm[0],reduced,atol=1e-4)
        # Mixture CDF at truth gives equal-tail coverage without extra noise draws.
        y=t.head_true.double().flatten()
        cdf=torch.cat([torch.special.ndtr((y[j:j+512]-heads[:,j:j+512].double())/.48).mean(0) for j in range(0,22500,512)]).cpu().numpy().reshape(150,150)
        t3=time.perf_counter()
        return km,hm,cdf,dict(forward_s=t1-t0,summary_s=t2-t0,summary_with_cdf_s=t3-t0,draws=count)
def main():
    b=setupB()
    dev=torch.device('cuda')
    data=bm.load_dataset_from_dir(DATA)
    net,stats=cuda_net()
    records,spreads,diagnostics=[],[],[]
    for i,name in b.CASES.items():
        dest=C1/str(i)
        t,ins,ck=target1(b,bm,i,data,net,stats,dev)
        sm=rd(dest/'svi_metrics.json')
        mm=rd(dest/'mcmc_metrics.json')
        assert sm['guide']=='diagonal Gaussian' and sm['learning_rate']==.035 and sm['iterations']==500
        assert sm['seed']==b.SEED+100 and mm['chains']==4
        mc=b.arrays(dest/'posterior_samples_mcmc.npz')['z']
        assert mc.shape==(4,2000,64) and np.isfinite(mc).all()
        assert math.isclose(sum(r['wall_seconds'] for r in mm['chain_metrics']),mm['sequential_chain_wall_seconds'])
        for j,chain in enumerate(mm['chain_metrics']):
            raw=b.arrays(dest/f'posterior_samples_mcmc_chain{j+1:02d}.npz')
            np.testing.assert_array_equal(raw['z'],mc[j])
            assert chain['seed']==b.SEED+1000+j*101 and chain['retained_samples']==2000 and chain['warmup_steps']==1000
            assert chain['target_accept_probability']==.8 and chain['max_tree_depth']==10 and raw['inverse_mass_0'].shape==(64,)
            assert len(raw['divergence_indices'])==chain['divergence_count']
        zt=torch.from_numpy(mc)
        rhat=bm.split_gelman_rubin(zt,chain_dim=0,sample_dim=1).numpy()
        ess=bm.effective_sample_size(zt,chain_dim=0,sample_dim=1).numpy()
        corr=np.corrcoef(mc.reshape(-1,64),rowvar=False)
        off=np.abs(corr[np.triu_indices(64,k=1)])
        assert all(np.isfinite(x).all() for x in (rhat,ess,off))
        assert abs(rhat.max()-mm['r_hat_max'])<1e-5 and abs(ess.min()-mm['ess_min'])<.1
        np.savez(dest/'nuts_diagnostics.npz',rhat=rhat,ess=ess,correlation=corr)
        ds=dict(max_rhat=float(rhat.max()),min_ess=float(ess.min()),divergences=mm['divergence_count'],
                mean_abs_latent_corr=off.mean(),max_abs_latent_corr=off.max(),
                retained=8000,warmup_s=mm['warmup_seconds_total'],sampling_s=mm['sampling_seconds_total'])
        diagnostics.append(dict(case_id=i,**ds))
        rng=np.random.default_rng(b.SEED+9117)
        speed=mm['sequential_chain_wall_seconds']/sm['inference_wall_seconds']
        for method,raw,sec,metrics in [('SVI',b.arrays(dest/'posterior_samples_svi.npz')['z'],sm['inference_wall_seconds'],sm),
                                      ('NUTS',mc.reshape(-1,64),mm['sequential_chain_wall_seconds'],mm)]:
            assert raw.shape==((5000 if method=='SVI' else 8000),64) and np.isfinite(raw).all()
            idx=rng.choice(len(raw),5000,replace=False)
            old=b.arrays(B/f'benchmark/{name}_{i}/{method}_maps.npz')
            np.testing.assert_array_equal(old['draw_indices'],idx)
            km,hm,cdf,dt=propagate(b,t,raw[idx])
            assert np.isfinite(cdf).all()
            sd_disc=np.hypot(hm[1],.48)
            disc_g=np.abs(hm[0]-ins['truth_head'])<=1.96*sd_disc
            disc_q=(cdf>=.025)&(cdf<=.975)
            row=dict(case_id=i,scenario=name,method=method,
                     **b.summarize(ins['truth_logk'],km,'lnK'),**b.summarize(ins['truth_head'],hm,'head'),
                     head_disc_mean_sd=sd_disc.mean(),head_disc_gaussian95=disc_g.mean(),head_disc_equal_tail95=disc_q.mean(),
                     head_disc_covered_g=int(disc_g.sum()),head_disc_covered_q=int(disc_q.sum()),
                     online_s=sec,online_nuts_over_svi=speed,online_surrogate_evals=metrics['pi_unet_inference_evaluations'],
                     **dt,**(ds if method=='NUTS' else {}))
            np.savez_compressed(dest/f'{method}_maps.npz',draw_indices=idx,z=raw[idx],truth_head=ins['truth_head'],
                                truth_logk=ins['truth_logk'],**b.map_arrays(km,'lnK'),**b.map_arrays(hm,'head'),
                                head_disc_sd=sd_disc,head_disc_cdf_at_truth=cdf)
            for k,truth,maps in [('lnK',ins['truth_logk'],km),('head',ins['truth_head'],hm)]:
                for version,mu,sd in [('archive',old[k+'_mean'],old[k+'_sd']),('C',maps[0],maps[1])]:
                    spreads.append(dict(case_id=i,method=method,draws=5000,variable=k,version=version,**spread(mu,sd,truth)))
            records.append(row)
            note(i,method,sec,row['lnK_rmse'],row['head_rmse'],row['head_disc_equal_tail95'])
        speed_all=(records[-1]['online_s']+records[-1]['summary_with_cdf_s'])/(records[-2]['online_s']+records[-2]['summary_with_cdf_s'])
        for r in records[-2:]: r['with_summary_speedup']=speed_all
        table(C1/'benchmark.csv',records)
        table(C1/'spread_error.csv',spreads)
        table(C1/'diagnostics.csv',diagnostics)
    save(C1/'results.json',dict(benchmark=records,diagnostics=diagnostics,spread_error=spreads,
         convergence_pass=all(x['max_rhat']<=1.01 and x['divergences']==0 for x in diagnostics)))
if __name__=='__main__': main()