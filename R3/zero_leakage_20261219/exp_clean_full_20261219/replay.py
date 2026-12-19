from m1 import *
bb=defs(B/'run_block_b_3case_svi_nuts.py','draw_maps map_arrays score summarize require',globals())
rp=defs(C/'replay_c1.py','spread propagate',globals(),[('/.48).mean(0)','/DISC).mean(0)')])
def inspect_chains(i):
    out=M1/str(i)
    sm,mm=js(out/'svi_metrics.json'),js(out/'mcmc_metrics.json')
    assert sm['seed']==SEED+100 and sm['guide']=='diagonal Gaussian' and (sm['iterations'],sm['learning_rate'])==(500,.035)
    assert len(rows(out/'figure_source_data/svi_elbo.csv'))==500
    z=npz(out/'posterior_samples_svi.npz')
    finite(z)
    draws=np.random.default_rng(SEED+100+7001).standard_normal((5000,64))
    np.testing.assert_array_equal(z['z'],(z['loc']+z['scale']*draws).astype('f'))
    mc=npz(out/'posterior_samples_mcmc.npz')['z']
    assert mc.shape==(4,2000,64) and np.isfinite(mc).all() and mm['chains']==4
    for j,c in enumerate(mm['chain_metrics']):
        assert c==js(out/f'chain_metrics/chain_{j+1:02d}.json')
        assert (c['seed'],c['warmup_steps'],c['retained_samples'],c['target_accept_probability'],c['max_tree_depth'])==(SEED+1000+101*j,1000,2000,.8,10)
        a=npz(out/f'posterior_samples_mcmc_chain{j+1:02d}.npz')
        finite(a)
        assert a['inverse_mass_0'].shape==(64,) and (a['inverse_mass_0']>0).all()
        assert len(a['divergence_indices'])==c['divergence_count']
        np.testing.assert_array_equal(a['z'],mc[j])
    ts=sm['inference_wall_seconds'];tn=mm['sequential_chain_wall_seconds']
    assert math.isclose(tn,sum(x['wall_seconds'] for x in mm['chain_metrics']))
    xt=torch.from_numpy(mc)
    rh=bm.split_gelman_rubin(xt,chain_dim=0,sample_dim=1).numpy()
    ess=bm.effective_sample_size(xt,chain_dim=0,sample_dim=1).numpy()
    assert abs(mm['r_hat_max']-rh.max())<1e-5 and abs(mm['ess_min']-ess.min())<.1
    cc=np.corrcoef(mc.reshape(-1,64),rowvar=False);off=np.abs(cc[np.triu_indices(64,1)])
    diagfile=out/'nuts_diagnostics.npz'
    if diagfile.exists():
        archived=npz(diagfile)
        for name,actual in [('rhat',rh),('ess',ess),('correlation',cc)]:
            np.testing.assert_allclose(archived[name],actual,rtol=1e-6,atol=1e-7)
    else:save(diagfile,rhat=rh,ess=ess,correlation=cc)
    diag=dict(case=i,max_rhat=float(rh.max()),min_ess=float(ess.min()),divergences=mm['divergence_count'],
        mean_abs_corr=off.mean(),max_abs_corr=off.max(),svi_s=ts,nuts_s=tn,speedup=tn/ts,
        warmup_s=mm['warmup_seconds_total'],sampling_s=mm['sampling_seconds_total'],
        svi_evals=sm['pi_unet_inference_evaluations'],nuts_evals=mm['pi_unet_inference_evaluations'])
    return diag,z['z'],mc.reshape(-1,64)
def main(from_maps=False):
    if not from_maps:
        gpu_check()
        net,st=network()
    diags=[];fits=[];spread=[]
    for i in REPS:
        if from_maps:f=inputs(i,True)
        else:t,f=target(i,net,st)
        d,s,n=inspect_chains(i)
        diags.append(d)
        rng=np.random.default_rng(SEED+9117)
        for key,z in [('SVI',s),('NUTS',n),('SVI20',None)]:
            out=M1/str(i)/(key+'_maps.npz')
            if z is not None:
                idx=rng.choice(len(z),5000,replace=False)
                ref=B/f'benchmark/{str(f["scenario"])}_{i}/replay/{key}_maps.npz'
                if ref.exists():
                    with np.load(ref) as fix:np.testing.assert_array_equal(idx,fix['draw_indices'])
                if from_maps:
                    saved=npz(out)
                    np.testing.assert_array_equal(idx,saved['draw_indices'])
                    np.testing.assert_array_equal(z[idx],saved['z'])
                    for name,value in [('truth_logk',f['true']),('truth_head',f['head_true']),('prior_mean',f['learned'])]:
                        np.testing.assert_array_equal(saved[name],value)
                    km,hm=(np.stack([saved[field+'_'+k] for k in ('mean','sd','q025','q975')]) for field in ('lnK','head'))
                    cdf=saved['head_val_disc_cdf_at_truth']
                    timing=js(M1/str(i)/(key+'_cpu.json'))
                    assert timing['draws']==5000
                else:
                    km,hm,cdf,timing=rp.propagate(bb,t,z[idx])
                extra=dict(z=z[idx],draw_indices=idx,head_val_disc_cdf_at_truth=cdf)
                timing.update(online_s=d[key.lower()+'_s'])
            else:
                a=npz(OLD/f'fits/table2_150_joint_svi_base_300_{i}_{SEEDS[0]}.npz')
                def grids(x):
                    return np.stack((x.mean(0),x.std(0),*np.quantile(x,[.025,.975],axis=0)))
                km=grids(a['k_draws']);hm=grids(a['h_draws'])
                for arr,k in [(km,'logk'),(hm,'head')]:
                    for p,suffix in enumerate(['mean','sd']):np.testing.assert_array_equal(arr[p],a[k+'_'+suffix])
                timing=dict(draws=20);extra=dict(k_draws=a['k_draws'],h_draws=a['h_draws'])
            v=dict(truth_logk=f['true'],truth_head=f['head_true'],prior_mean=f['learned'],
                k_points=f['k_points'],head_points=f['head_points'],**bb.map_arrays(km,'lnK'),**bb.map_arrays(hm,'head'),**extra)
            for field,truth,grid in [('lnK',f['true'],km),('head',f['head_true'],hm)]:
                v[field+'_error']=grid[0]-truth
                v[field+'_abs_error']=np.abs(v[field+'_error'])
                spread.append(dict(case=i,method=key,variable=field,draws=timing['draws'],**rp.spread(grid[0],grid[1],truth)))
            if from_maps and z is not None:
                for k in v:np.testing.assert_array_equal(saved[k],v[k])
            else:save(out,**v)
            fits.append(dict(case=i,method=key,**timing,**bb.summarize(f['true'],km,'lnK'),**bb.summarize(f['head_true'],hm,'head'),fields=out.relative_to(D).as_posix()))
            fits[-1].update(lnK_MAE=v['lnK_abs_error'].mean(),head_MAE=v['head_abs_error'].mean(),
                high_K_Jaccard=bm.jaccard_high_k(f['true'],km[0]),mean_posterior_SD_lnK=km[1].mean(),
                median_posterior_SD_lnK=np.median(km[1]),mean_95_interval_width_lnK=np.mean(km[3]-km[2]))
            note(i,key,fits[-1]['lnK_rmse'],fits[-1]['head_rmse'])
        table(M1/'diagnostics.csv',diags);table(M1/'replay.csv',fits);table(M1/'spread.csv',spread)
    write(M1/'replay.json',dict(results=fits,spread=spread,diagnostics=diags,pooled_speedup=sum(x['nuts_s'] for x in diags)/sum(x['svi_s'] for x in diags)))
    if not from_maps:gpu_check()
if __name__=='__main__':main(from_maps=sys.argv[1:]==['--from-maps'])
