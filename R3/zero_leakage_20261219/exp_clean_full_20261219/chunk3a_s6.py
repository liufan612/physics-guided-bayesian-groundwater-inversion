"""Common-layout evaluation. No calls to the Module 3 workflow."""
from tables import *
M=D/'m2'
labels={'idw':'Joint SVI · IDW','constant_0.18':'SVI · constant 0.18','constant_1.00':'SVI · constant 1.00',
        'es_mda':'ES-MDA','randomized_map':'Randomized MAP','vidgp':'VI-DGP','kldnn':'KL-DNN','picd':'PICD'}
single=('es_mda','randomized_map','vidgp','kldnn','picd')
keys='method method_name prior rho heads members head_source timing'.split()
cols=SCORES+['seconds','solver_s','coverage95_pct','qcoverage95_pct','head_cov_pct','width95','qwidth95']
def record(i,method,p,group,sec,actual,seed=None,heads=300,ref=None):
    f=inputs(i)
    p=source(p)
    v=npz(p)
    scores=grid_metrics(f,v)
    if 'head_cov' in scores:scores['head_cov_pct']=100*scores['head_cov']
    if ref is not None:check_metrics(scores,ref)
    assert float(sec)>0 and int(v['fit_seed'])==actual
    prior='Conv-VAE' if method=='vidgp' else 'constant' if method.startswith('constant') else 'IDW'
    rho=float(method.split('_')[1]) if prior=='constant' else None if method=='vidgp' else .18
    members={'randomized_map':40,'kldnn':40,'picd':1}.get(method,200)
    if method!='picd':assert v['z'].shape==(members,64)
    else:assert v['z'].shape==(64,)
    if method in ('idw','constant_0.18','constant_1.00'):
        assert seed in SEEDS and actual==seed+37*i+heads
    if method=='idw':
        assert float(v['sigma'])==.30
        check_metrics(scores,next(q for q in IDW_REF if q['code']==Path(p).stem))
    if prior=='constant':
        assert float(v['rho'])==rho and int(v['n_h'])==heads and float(v['sigma_h'])==.3 and float(v['sigma_k'])==.2
    phrow=physical_index(group)[p]
    assert phrow['normal_termination'] and phrow['case']==i
    ph=physical_data(p,group)
    vp=npz(ph['physical'])
    np.testing.assert_array_equal(vp['logk_mean'],v['logk_mean'])
    rm,r2=metrics(f['head_true'],vp['mf6_head'])
    assert (rm,r2)==(ph['mf6_rmse'],ph['mf6_r2'])
    if 'mf6_head' in v:np.testing.assert_array_equal(v['mf6_head'],vp['mf6_head'])
    archive=method in ('kldnn','picd')
    timing='archived' if archive else 'retimed' if method=='idw' else 'new'
    return dict(case=i,scenario=SCENARIOS[i//55],method=method,method_name=labels[method],prior=prior,rho=rho,heads=heads,n_k=231,
                members=members,seed=seed,fit_seed=actual,fields=p,seconds=sec,timing=timing,head_source=method if archive else 'forward150',
                sigma_h=.30,sigma_k=.20,**scores,**ph)
def collapse(fits):
    cases=summarize(fits,['case','scenario']+keys,cols)
    for r in cases:
        r['fits_per_case']=r.pop('n')
        assert r['fits_per_case']==(1 if r['method'] in single else 3)
    summary=summarize(cases,keys+['fits_per_case'],cols,True)
    assert all(x['n']==15 for x in summary)
    for x in summary:
        x.update(cases=15,n_k=231,layout='common_idw',sigma_h=.30,sigma_k=.20,role='joint' if x['heads'] else 'K-only control')
    return cases,summary
def prepare():
    global IDW_REF
    IDW_REF=rows(OLD/'synthetic_all_fits.csv')
    timing=js(M/'idw_timing.json')
    assert len(timing)==45 and max(x['archived_draw_replay_max_delta'] for x in timing)<5e-5
    assert not any(x['loss_initial_diff'] for x in timing)
    fits=[]
    for t in timing:
        i=t['case'];seed=t['seed']
        p=original(i,300,seed)
        assert t['fields']==source(p)
        fits.append(record(i,'idw',p,'frozen',t['seconds'],t['fit_seed'],seed))
    constants=[]
    for r in js(M/'constant.json'):
        i=r['case_id'];rho=r['rho'];nh=r['n_head_obs']
        rec=record(i,f'constant_{rho:.2f}',r['fields'],'constant',r['seconds'],r['fit_seed'],r['seed'],nh,r)
        constants.append({**r,**physical_data(r['fields'],'constant')})
        fits.append(rec)
    assert len(index(constants,'case_id','rho','n_head_obs','seed'))==180
    publish('constant_fits',constants)
    overall,by_seed,by_case=pair_summary(constants)
    publish('constant',overall);publish('constant_by_seed',by_seed);publish('constant_by_case',by_case)
    check=js('checks/chunk3a_leakage.json')
    assert not check['overlap'] and len(check['common_records'])==30
    for r in js('checks/baselines.json'):
        fits.append(record(r['case'],r['method'],r['fields'],'frozen',r['seconds'],r['fit_seed'],ref=r))
    assert len(fits)==255
    write(M/'fixed_3a.json',fits)
    cases,summary=collapse(fits)
    for r in summary:note(r['method'],r['heads'],*[round(r[k],5) for k in ['k_rmse','k_r2','head_rmse','mf6_rmse','seconds']])
    publish('TableS6_controls',[r for r in summary if not r['heads']])
    publish('TableS6_controls_by_case',[r for r in cases if not r['heads']])
    publish('TableS6_controls_fits',[r for r in fits if not r['heads']])
    from physical import direct
    anomalies=[]
    for x in constants:
        if x['case_id']!=54 or x['rho']!=1.:continue
        p=physical_index('constant')[x['fields']]
        b=direct(Path(p['workspace']))
        assert b['max_abs_diff_m']<1e-3
        anomalies.append(dict(case=54,rho=1.,heads=x['n_head_obs'],seed=x['seed'],mf6_rmse=x['mf6_rmse'],head_rmse=x['head_rmse'],
                              fields=x['fields'],workspace=p['workspace'],normal_termination=p['normal_termination'],budget_pct=p['budget_pct'],**b))
    assert len(anomalies)==6
    publish('TableS6_case54_direct',anomalies)

def bundle(i,rr):
    assert len(rr)==14
    items=[]
    manifest=[]
    dest=f'maps/FigS16/case_{i}.npz'
    for r in rr:
        key=r['method'].replace('.','')+('_'+str(r['seed']) if r['seed'] else '')
        items.append((key,r))
        manifest.append(dict(case=i,scenario=r['scenario'],method=r['method'],rho=r['rho'],heads=300,seed=r['seed'],fit_seed=r['fit_seed'],
                      bundle=dest,prefix=key,source_fields=r['fields'],physical=r['physical']))
    save_fields('FigS16',i,items)
    with np.load(dest,allow_pickle=False) as m:
        assert len(m['k_points'])==231 and len(m['head_points'])==300
        for key,r in items:
            for short,name,truth in [('k','logk_mean','truth_logk'),('head','head_mean','truth_head'),('mf6','mf6_head','truth_head')]:
                pred=m[key+'_'+name]
                assert pred.shape==(150,150)
                assert abs(metrics(m[truth],pred)[0]-r[short+'_rmse'])<1.e-12
    return manifest

def finish():
    fits=js(M/'fixed_3a.json')
    modern=js(M/'modern.json')
    assert len(modern)==45 and len(js(P/'modern.json'))==45
    for r in modern:
        fits.append(record(r['case'],r['method'],r['fields'],'modern',r['seconds'],r['fit_seed'],ref=r))
    joint=[r for r in fits if r['heads']==300]
    assert len(fits)==300 and len(index(joint,'case','method','fit_seed'))==210
    order=list(labels)
    fits.sort(key=lambda r:(-r['heads'],order.index(r['method']),r['case'],r['fit_seed']))
    cases,summary=collapse(fits)
    main=[r for r in summary if r['heads']==300]
    jc=[r for r in cases if r['heads']==300]
    assert len(main)==8 and len(jc)==120
    reference=next(x for x in js(T/'IDW_3seed.json') if x['mode']=='base' and x['heads']==300)
    check_metrics(main[0],reference,keys=SCORES)
    publish('TableS6_fits',joint)
    publish('TableS6_by_case',jc)
    publish('TableS6_by_scenario',summarize(jc,['method','scenario'],cols,True))
    publish('TableS6_15cases',main)
    publish('TableS6',main)
    publish('TableS6_15cases_with_controls',summary)
    write(T/'group_table_s6.json',dict(table_s6=main,table_s6_by_case=jc))
    for r in summary:note(r['method'],r['heads'],*[round(r[k],5) if r.get(k)!=None else '-' for k in ['k_rmse','k_r2','coverage95_pct','qcoverage95_pct','head_rmse','mf6_rmse','seconds']])
    manifest=[]
    import concurrent.futures as cf
    def one(i):return bundle(i,[r for r in joint if r['case']==i])
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        for group in pool.map(one,TEST):manifest.extend(group)
    assert len(index(manifest,'case','prefix'))==210
    publish('FigS16_fields',manifest)
    note('15 bundles ready')
if __name__=='__main__':
    for a in sys.argv[1:]:{'prepare':prepare,'finish':finish}[a]()
