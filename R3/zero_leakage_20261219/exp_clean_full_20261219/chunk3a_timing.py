"""Independent single-case timing. Always score the untouched archived fit."""
from inversion import *
M=D/'m2'
def retime():
    net,st=start()
    b=basis()
    t=a.Target(net,st,300)
    fit=a.SVIFit(t)
    f=inputs(50)
    t.set_data(f,f['idw'],b)
    a.timed(t,lambda:fit.run(45,steps=3))
    out=[]
    cols=('z','logk_mean','logk_sd','head_mean','head_sd','q025','q975')
    for i in TEST:
        f=inputs(i)
        t.set_data(f,f['idw'],b)
        check_sig(t,231,300)
        for seed in SEEDS:
            src=original(i,300,seed)
            ref=npz(src)
            actual=seed+37*i+300
            assert int(ref['fit_seed'])==actual and float(ref['sigma'])==.30
            dest=M/f'timing/online_{i}_{seed}.npz'
            if not dest.is_file():
                v,dt=a.timed(t,lambda:fit.run(actual,steps=500,draws=200))
                save(dest,**v,seconds=dt,fit_seed=actual,epoch=144,case_id=i,seed=seed)
            v=npz(dest)
            assert v['z'].shape==(200,64) and int(v['fit_seed'])==actual
            r=dict(case=i,seed=seed,fit_seed=actual,fields=source(src),timing_output=source(dest),
                   seconds=float(v['seconds']),old_seconds=float(ref['seconds']))
            # Check the archived predictions by replaying the very same z, without refitting.
            with torch.no_grad():q=t.summarize(a.cuda(ref['z']))
            r['archived_draw_replay_max_delta']=max(float(np.abs(a.cpu(q[k])-ref[k]).max()) for k in q)
            for k in cols:r[k+'_max_delta']=float(np.abs(v[k]-ref[k]).max())
            for k,tr in [('head','head_true'),('logk','true')]:
                r[k+'_rmse_abs_delta']=abs(metrics(f[tr],v[k+'_mean'])[0]-metrics(f[tr],ref[k+'_mean'])[0])
            r['loss_initial_diff']=abs(float(v['loss_initial'])-float(ref['loss_initial']))
            r['independent_refit_within_5e_5']=max(r[k+'_max_delta'] for k in cols)<5e-5
            out.append(r)
        table(M/'idw_timing.csv',out)
        note('IDW',i,[round(x['seconds'],4) for x in out[-3:]],r['archived_draw_replay_max_delta'],r['head_rmse_abs_delta'])
    assert len(out)==45
    write(M/'idw_timing.json',out)
    gpu_check()
    note('IDW archived draw replay',max(x['archived_draw_replay_max_delta'] for x in out))
if __name__=='__main__':retime()
