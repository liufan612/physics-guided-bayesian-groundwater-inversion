from inversion import *
M=D/'m2'
def clean_idw():
    net,st=start()
    b=basis()
    t=a.Target(net,st,300);fit=a.SVIFit(t)
    f=inputs(50);t.set_data(f,f['idw'],b)
    with torch.no_grad():t.summarize(fit.run(45,steps=3)[0])
    torch.cuda.synchronize()
    out=[]
    for i in TEST:
        f=inputs(i)
        t.set_data(f,f['idw'],b)
        check_sig(t,231,300)
        for seed in SEEDS:
            path=original(i,300,seed)
            ref=npz(path);actual=seed+37*i+300
            v,dt=a.timed(t,lambda:fit.run(actual))
            delta={k:np.max(abs(v[k]-ref[k])) for k in ['z','logk_mean','head_mean','logk_sd','head_sd','q025','q975']}
            row=dict(case=i,seed=seed,fit_seed=actual,fields=source(path),seconds=dt,old_seconds=float(ref['seconds']),
                **{k+'_max_delta':x for k,x in delta.items()})
            out.append(row)
            if max(delta.values())>0:save(M/f'timing/retimed_{i}_{seed}.npz',**v,seconds=dt,fit_seed=actual)
            assert max(delta.values())<5e-5,delta
        table(M/'idw_timing.csv',out)
        note('IDW clean times',i,[round(r['seconds'],4) for r in out[-3:]],max(delta.values()))
    write(M/'idw_timing.json',out)
    gpu_check()
def archived():
    sys.path.insert(0,str(KL))
    from network import build,predict
    net,st=start()
    check=defs(KL/'inverse.py','cuda check_fit',dict(globals(),predict=predict))
    ck=torch.load(KL/'kldnn.pt',map_location='cpu',weights_only=True)
    assert list(ck['ids'])==TRAIN and ck['record']==js(KL/'training.json')['fit']
    rec=ck['record']
    kn=build(rec,rec['config'])
    kn.load_state_dict(ck['weights']);kn.eval().requires_grad_(False)
    p={k:v.cuda() for k,v in ck['projectors'].items()}
    bb=scaled(basis())
    best=js(VP/'picd_tuning.json')['selected']
    out=[]
    for method,top,filename in [('kldnn',KL,'kldnn_15cases.csv'),('picd',VP,'verified_fits.csv')]:
        recs=[x for x in rows(top/filename) if x['layout']==COMMON and x['method_id']==method]
        assert sorted(int(r['case_id']) for r in recs)==TEST
        for r in recs:
            i=int(r['case_id']);f=inputs(i);obs=observations(f)
            path=top/r['fields'];v=npz(path);finite(v)
            seed=int(v['fit_seed'])
            assert seed==int(r['fit_seed'])==SEEDS[0]+37*i+300+(300000 if method=='kldnn' else 600000)
            if method=='kldnn':
                assert (float(r['sigma_k']),float(r['sigma_h']),int(r['members']),int(r['adam_steps']),int(r['kle_rank']))==(.20,.3,40,500,64)
                for k in ('k_points','head_points','k_values','head_values'):np.testing.assert_array_equal(v[k],obs[k])
                np.testing.assert_array_equal(v['prior_mean'],obs['mu'])
                audit=check.check_fit(COMMON,i,seed,obs,bb,v,kn,p)
                assert audit['decreased']==40
            else:
                with torch.no_grad():err=vi.check_picd(path,v,obs,bb,best)
                audit=dict(picd_pde_error=err)
            row=grid_metrics(f,v)
            row['mf6_rmse'],row['mf6_r2']=metrics(f['head_true'],v['mf6_head'])
            row['seconds']=float(v['seconds'])
            delta=check_metrics(row,r,atol=2e-10)
            assert b'normal termination' in (top/r['mf6_workspace']/'mfsim.lst').read_bytes().lower()
            out.append(dict(case=i,method=method,fit_seed=seed,fields=source(path),max_metric_delta=delta,**row,**audit))
            note('common layout archive',method,i,delta)
    table('checks/baselines.csv',out);write('checks/baselines.json',out)
def modern():
    net,st=start()
    base=basis();kl=scaled(base)
    vae,vc=vi.load_vae(str(VP/'convvae'))
    assert vc==js(VP/'vae_fit.json')['config'] and vc['train_ids']==TRAIN
    lr=js(VP/'vi_tuning.json')['selected_lr'];assert lr==.025
    t=c.Target(net,st,300);rm=c.RandomizedMAP(t)
    o=inputs(50)
    t.set_data(o,o['idw'],base)
    with torch.no_grad():
        t.summarize(c.es_mda(t,45)[0])
        t.summarize(torch.zeros((40,64),device=DEVICE));rm.objective()
    torch.cuda.synchronize()
    out=[]
    for i in TEST:
        f=inputs(i);obs=observations(f)
        t.set_data(f,f['idw'],base);check_sig(t,231,300)
        for method,off in [('es_mda',200000),('randomized_map',300000),('vidgp',500000)]:
            p=M/f'fits/{method}_{i}.npz'
            seed=SEEDS[0]+37*i+300+off
            if not p.exists():
                if method=='vidgp':
                    v=vi.DeepPrior(vae,vc,net,st,obs).optimize(seed,lr,steps=750)
                else:
                    v,dt=c.timed(t,lambda:c.es_mda(t,seed) if method=='es_mda' else rm.run(seed))
                    v.update(fit_seed=seed,seconds=dt)
                save(p,**v,method=method,case_id=i,sigma_h=.3,sigma_k=.2,epoch=144)
            v=npz(p);finite(v)
            assert int(v['fit_seed'])==seed and int(v['epoch'])==144 and int(v['case_id'])==i
            assert v['z'].shape==((40 if method=='randomized_map' else 200),64)
            with torch.no_grad():
                audit=dict(max_field_delta=vi.replay_samples(v,obs,f['idw'],kl,vae,vc,net,st,method))
            if method=='es_mda':audit['max_gain_delta']=c.es_audit(v,c.cpu(t.y).astype(float),c.cpu(t.sigma).astype(float))
            if method=='randomized_map':
                audit['improved']=int((v['cost_final']<v['cost_initial']).sum())
                assert audit['improved']==40
                alt=npz(KL/f'fields/common_idw_{i:04d}.npz')
                for k in ['z0','ystar']:np.testing.assert_array_equal(v[k],alt[k])
            if method=='vidgp':assert len(v['neg_elbo'])==750
            out.append(dict(case=i,method=method,fit_seed=seed,fields=source(p),seconds=float(v['seconds']),**audit,**grid_metrics(f,v)))
            table(M/'modern.csv',out)
            note('modern',len(out),method,i,out[-1]['k_rmse'],out[-1]['seconds'])
    assert len(out)==45
    write(M/'modern.json',out);gpu_check()
if __name__=='__main__':dict(timing=clean_idw,archived=archived,modern=modern)[sys.argv[1]]()
