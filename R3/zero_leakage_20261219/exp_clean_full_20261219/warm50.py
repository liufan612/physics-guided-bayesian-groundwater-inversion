"""Standalone repeat of the timed SVI block. All fitting outputs go to cache."""
from m1 import *

def main():
    gpu_check()
    pyro.enable_validation(True)
    out=M1/'50'
    raw=js(out/'svi_metrics.json')
    t,_=target(50,*network())
    for mode,steps in [('warmup',30),('repeat',500)]:
        dest=local(D/'cache'/'case50_warm'/mode/'figure_source_data'/'svi_elbo.csv').parent.parent
        assert dest != out and dest.is_relative_to(D/'cache')
        gpu_check()
        torch.cuda.synchronize()
        # run_svi resets the parameter store, optimizer, RNG and target counter.
        z,timed=bm.run_svi(t,steps,5000,.035,SEED+100,dest)
        torch.cuda.synchronize()
        if mode=='warmup':
            warmup=timed['inference_wall_seconds']
    gpu_check()
    keys=['iterations','learning_rate','seed','algorithm','guide','posterior_latent_samples',
          'optimizer','pi_unet_inference_evaluations']
    assert all(raw[k]==timed[k] for k in keys) and np.isfinite(z).all()
    tn=[js(M1/str(i)/'mcmc_metrics.json')['sequential_chain_wall_seconds'] for i in REPS]
    ts=[js(M1/str(i)/'svi_metrics.json')['inference_wall_seconds'] for i in REPS]
    new=timed['inference_wall_seconds']
    tw=[new,*ts[1:]]
    result=dict(case=50,**{k:raw[k] for k in keys},device=torch.cuda.get_device_name(),pid=os.getpid(),
        warmup_iterations=30,excluded_warmup_s=warmup,raw_svi_wall_seconds=ts[0],warm_svi_wall_seconds=new,
        inference_wall_seconds=new,raw_case_speedup=tn[0]/ts[0],warm_case_speedup=tn[0]/new,
        cases=REPS,nuts_s=tn,svi_s_raw=ts,svi_s_adjusted=tw,total_nuts_s=sum(tn),
        total_raw_svi_s=sum(ts),total_adjusted_svi_s=sum(tw),pooled_raw_speedup=sum(tn)/sum(ts),
        pooled_warm_speedup=sum(tn)/sum(tw),raw_elbo=raw['final_elbo'],repeat_elbo=timed['final_elbo'],
        max_abs_param_delta=max(float(np.max(np.abs(np.array(raw[k])-timed[k]))) for k in ['variational_loc','variational_scale']),
        time_definition='Original bm.run_svi inference_wall_seconds: 500 fresh SVI steps. Excludes sampling, I/O, replay and MF6. Only Case 50 replaced for adjusted pool.',
        fitted_samples_used_for_replay=False)
    write(out/'svi_warm_timing.json',result)
    note('Case 50 timing',result)
    return result

if __name__=='__main__':
    main()
