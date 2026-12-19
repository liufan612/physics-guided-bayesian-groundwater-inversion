from design import *
from collections import defaultdict
from functools import lru_cache
T=D/'tables'
P=D/'physical'
@lru_cache(None)
def physical_index(name):
    rs=js(P/(name+'.json'))
    idx={v['fields']:v for v in rs}
    assert len(idx)==len(rs)
    return idx
def physical_data(p,group):
    ph=physical_index(group)[p]
    return {k:ph[k] for k in ['physical','mf6_rmse','mf6_r2','head_to_mf6_rmse','extreme_cells','solver_s']}
def summarize(data,by,cols,sd=False):
    g=defaultdict(list)
    for r in data:g[tuple(r[k] for k in by)].append(r)
    out=[]
    for label,items in g.items():
        row=dict(zip(by,label),n=len(items))
        for k in cols:
            vals=[r[k] for r in items if r.get(k)!=None]
            if not vals:continue
            assert len(vals)==len(items),(label,k,len(vals))
            row[k]=math.fsum(vals)/len(vals)
            if sd and len(vals)>1:row[k+'_sd']=np.std(vals,ddof=1)
        out.append(row)
    return out
def index(data,*keys):
    idx={tuple(r[k] for k in keys):r for r in data}
    assert len(idx)==len(data)
    return idx
def publish(name,data):
    table(T/(name+'.csv'),data)
    write(T/(name+'.json'),data)
    return data
def save_fields(folder,i,items,fig=False):
    f=inputs(i,fig)
    out=dict(truth_logk=f['true'],truth_head=f['head_true'],k_points=f['k_points'],head_points=f['head_points'][:300],
             k_values=f['k_values'],head_values=f['head_values'][:300],idw_prior=f['idw'])
    if fig:out['learned_prior']=f['learned']
    for key,row in items:
        v=npz(row['fields'])
        q=npz(row['physical'])
        np.testing.assert_array_equal(v['logk_mean'],q['logk_mean'])
        out[key+'_mf6_head']=q['mf6_head'];out[key+'_mf6_error']=q['mf6_error']
        for name in ['logk_mean','logk_sd','q025','q975','head_mean','head_sd','forward150_head']:
            if name in v:out[key+'_'+name]=v[name]
        out[key+'_logk_error']=v['logk_mean']-f['true']
        out[key+'_head_error']=v['head_mean']-f['head_true']
        if 'forward150_head' in v:out[key+'_forward150_error']=v['forward150_head']-f['head_true']
    save(D/f'maps/{folder}/case_{i}.npz',**out)
SCORES='k_rmse k_r2 k_sd coverage95 qcoverage95 head_rmse head_r2 head_sd head_cov mf6_rmse mf6_r2 head_to_mf6_rmse'.split()
def benchmark():
    raw=js('m1/replay.json')
    main=[]
    for r in raw['results']:
        if r['method']=='SVI20':continue
        row={**r,**physical_data(r['fields'],'benchmark')}
        main.append(row)
    assert len(main)==6
    s4=publish('FigS4',[{k:r[k] for k in ['case','method','lnK_MAE','head_MAE','high_K_Jaccard','mean_posterior_SD_lnK','median_posterior_SD_lnK','mean_95_interval_width_lnK']} for r in main])
    publish('Table1',main);publish('Table1_diagnostics',raw['diagnostics'])
    spread=publish('Fig5_spread',raw['spread'])
    assert len(spread)==18 and {r['draws'] for r in spread}=={20,5000}
    sp=summarize(spread,['method','variable'],['r','sd_cv','error_cv','jaccard'])
    cfg=js('m1/guide_fits.json')
    g=[{**r,**physical_data(r['fields'],'benchmark')} for r in cfg if r['step']==1500]
    assert len(g)==72
    publish('FigS8_all',g)
    keys='logk_rmse logk_r2 sd_mean width95_mean coverage95_fraction spread_error_r latent_abs_corr_offdiag_mean latent_abs_corr_offdiag_max head_rmse_m head_r2 head_sd head_qcoverage head_gcoverage mf6_rmse mf6_r2'.split()
    publish('FigS8_by_case',summarize(g,['layout','prior','heads','guide','case'],keys))
    av=publish('FigS8',summarize(g,['layout','prior','heads','guide'],keys,True))
    assert all(a['n']==9 for a in av)
    return dict(table1=main,diagnostics=raw['diagnostics'],pooled_online_speedup=raw['pooled_speedup'],
                total_svi_s=sum(x['svi_s'] for x in raw['diagnostics']),total_nuts_s=sum(x['nuts_s'] for x in raw['diagnostics']),
                spread=spread,spread_means=sp,fig_s4=s4,fig_s8=av)
def table2():
    ref=js(OLD/'summary.json')['block1']['inversions']
    old={r['code']:r for r in ref['table2_cases']}
    audit=[];rr=[]
    for r in js('m4/classical.json'):
        i=r['case'];f=inputs(i,True)
        v=npz(r['fields'])
        y=physical_data(r['fields'],'classical')
        row=dict(case=i,method=r['method'],fields=r['fields'],head_source=r['head_source'],draws=0,
            forward150_head_rmse=r['forward150_head_rmse'],forward150_head_r2=r['forward150_head_r2'],**grid_metrics(f,v),**y)
        rr.append(row)
        check={**r,**y}
        if r['method']=='es':
            other=physical_data(f'm4/archive_check/es96_{i}.npz','classical')
            check['mf6_archive_rmse']=other['mf6_rmse']
            check['mf6_archive_file']=other['physical']
            check['archive_fields']=f'm4/archive_check/es96_{i}.npz'
        else:check['mf6_archive_rmse']=y['mf6_rmse']
        prev=next(x for x in rows(C/'c2_modern_baselines/table2.csv') if x['version']=='C' and int(x['case_id'])==i and x['method_id']==r['method'])
        check_metrics(dict(k_rmse=r['legacy_k_rmse'],head_rmse=r['legacy_head_rmse'],mf6_rmse=check['mf6_archive_rmse']),prev,atol=2e-7)
        audit.append(check)
    for i,method in product(REPS,['joint_svi','es_mda','randomized_map','vidgp','kldnn','picd']):
        p=original_t2(i,method)
        f=inputs(i,True);v=npz(p)
        scores=grid_metrics(f,v)
        ph=physical_data(source(p),'frozen')
        check_metrics({**scores,'mf6_rmse':ph['mf6_rmse'],'mf6_r2':ph['mf6_r2']},old[p.stem])
        if method=='joint_svi':
            v20=npz(f'm1/{i}/SVI20_maps.npz')
            for k in ['mean','sd']:
                np.testing.assert_array_equal(v['logk_'+k],v20['lnK_'+k])
                np.testing.assert_array_equal(v['head_'+k],v20['head_'+k])
        row=dict(case=i,method=method,fields=source(p),draws=int(old[p.stem]['draws']),
            head_source=method if method in ('kldnn','picd') else 'forward150_draw_mean',
            **scores,**ph)
        rr.append(row)
    assert len(index(rr,'case','method'))==30
    for i in REPS:save_fields('Table2_Fig3_5_8',i,[(r['method'],r) for r in rr if r['case']==i],True)
    publish('Table2_by_case',rr);publish('Table2_classical_dependency',audit)
    agg=publish('Table2',summarize(rr,['method','head_source','draws'],SCORES+['forward150_head_rmse','forward150_head_r2'],True))
    for rec in ref['table2']:
        if rec['mode']=='base':
            check_metrics(next(x for x in agg if x['method']==rec['method']),rec,keys=[k for k in SCORES if rec.get(k)!=None])
    return dict(table2=agg,table2_cases=rr,classical=audit)
def rec_from_sweep(row):
    group='frozen' if row['origin']=='frozen' else 'sweep'
    return {**row,**physical_data(row['fields'],group)}
def table_s6():
    fits=[]
    tm=index(js('m2/idw_timing.json'),'case','seed')
    for i,seed in product(TEST,SEEDS):
        t=tm[i,seed];p=original(i,300,seed)
        assert source(p)==t['fields']
        v=npz(p)
        fits.append(dict(case=i,method='idw',seed=seed,fit_seed=t['fit_seed'],fields=source(p),seconds=t['seconds'],
            timing='retimed',prior='IDW',head_source='forward150',members=200,**grid_metrics(inputs(i),v),**physical_data(source(p),'frozen')))
    for r in js('m3/sweep.json')['constant']:
        if r['n_head_obs']==0:continue
        f=rec_from_sweep(r)
        fits.append(dict(case=r['case_id'],method=f"constant_{r['rho']:.2f}",seed=r['seed'],fit_seed=r['fit_seed'],fields=r['fields'],
                  seconds=r['seconds'],timing='new',prior='constant',head_source='forward150',members=200,
                  **{k:f[k] for k in SCORES+['physical','extreme_cells','solver_s']}))
    for p,group in [('m2/modern.json','modern'),('checks/baselines.json','frozen')]:
        for r in js(p):
            i=r['case'];method=r['method'];s=grid_metrics(inputs(i),npz(r['fields']))
            ph=physical_data(r['fields'],group)
            check_metrics(s,r)
            if group=='frozen':check_metrics(ph,r,keys=['mf6_rmse','mf6_r2'])
            fits.append(dict(case=i,method=method,fit_seed=r['fit_seed'],fields=r['fields'],seconds=r['seconds'],
                timing='archived' if group=='frozen' else 'new',prior='ConvVAE' if method=='vidgp' else 'IDW',
                head_source=method if method in ('kldnn','picd') else 'forward150',
                members={'randomized_map':40,'kldnn':40,'picd':1}.get(method,200),**s,**ph))
    assert len(index(fits,'case','method','fit_seed'))==210
    cols=SCORES+['seconds','solver_s']
    cases=summarize(fits,['case','method','prior','members','head_source','timing'],cols)
    for x in cases:
        x['scenario']=SCENARIOS[x['case']//55]
        x['fits_per_case']=x.pop('n')
    assert len(cases)==120
    for i in TEST:
        items=[(r['method'].replace('.','')+('_'+str(r['seed']) if 'seed' in r else ''),r) for r in fits if r['case']==i]
        assert len(items)==14
        save_fields('FigS16',i,items)
    pp=publish('TableS6',summarize(cases,['method','prior','members','head_source','timing','fits_per_case'],cols,True))
    assert len(pp)==8 and all(x['n']==15 for x in pp)
    publish('TableS6_fits',fits);publish('TableS6_by_case',cases)
    publish('TableS6_by_scenario',summarize(cases,['method','scenario'],cols,True))
    return dict(table_s6=pp,table_s6_by_case=cases)
def cross_frozen():
    source_all=js(OLD/'summary.json')['block1']['inversions']
    delta=[];full=[]
    for i,mode,nh,seed in product(TEST,['base','eff'],[0,300,900],SEEDS):
        p=original(i,nh,seed,mode);v=npz(p);r=grid_metrics(inputs(i),v)
        full.append(dict(case=i,mode=mode,heads=nh,seed=seed,fields=source(p),**r,**physical_data(source(p),'frozen')))
    publish('IDW_all_frozen',full)
    means=summarize(full,['mode','heads'],SCORES)
    for r in means:
        ref=next(x for x in source_all['idw'] if x['n_train']==150 and x['mode']==r['mode'] and x['heads']==r['heads'])
        delta.append(check_metrics(r,ref,keys=[k for k in SCORES if k in ref]))
    publish('IDW_3seed',means)
    return full,means,max(delta)
def pair_summary(rr):
    byseed=[];bycase=[]
    cols='k_rmse head_rmse mf6_rmse coverage95 qcoverage95 k_r2 head_r2 mf6_r2 head_cov k_sd'.split()
    groups=defaultdict(list)
    for x in rr:groups[x['mode'],x['n_k_obs'],x['rho']].append(x)
    for (mode,nk,rho),items in groups.items():
        assert len(items)==90
        ii=index(items,'case_id','seed','n_head_obs')
        label=dict(mode=mode,n_k=nk,rho=rho)
        for i,seed in product(TEST,SEEDS):
            x=dict(**label,case=i,seed=seed)
            for nh in HEADS:
                z=ii[i,seed,nh]
                x.update({k+'_'+str(nh):z[k] for k in cols})
            bycase.append(x)
        for seed in SEEDS:
            x=dict(**label,seed=seed)
            for nh in HEADS:
                for k in cols:x[f'{k}_{nh}']=np.mean([ii[i,seed,nh][k] for i in TEST])
            for k in ['k','head','mf6']:
                u,v=(np.array([ii[i,seed,nh][k+'_rmse'] for i in TEST]) for nh in HEADS)
                x[k+'_reduction_pct']=100*(1-v.mean()/u.mean())
                x[k+'_mse_skill']=1-np.mean(v*v)/np.mean(u*u)
            byseed.append(x)
    names=[k for k in byseed[0] if k not in ('mode','n_k','rho','seed')]
    keys=['mode','n_k','rho']
    return summarize(byseed,keys,names,True),byseed,summarize(bycase,keys+['case'],[k for k in bycase[0] if k not in keys+['case','seed']])
def sweeps():
    data=js('m3/sweep.json')
    density=[rec_from_sweep(x) for x in data['density']]
    publish('Fig4_by_case',density)
    curve=publish('Fig4',summarize(density,['n_head_obs','seed'],SCORES,True))
    assert len(density)==len(index(density,'case_id','n_head_obs'))==135
    assert [x['n_head_obs'] for x in curve]==list(DENSITIES) and all(x['n']==15 and x['seed']==SEEDS[0] for x in curve)
    full,means,delta=cross_frozen()
    fr=index(full,'case','seed','mode','heads');checks=[]
    for r in density:
        if r['n_head_obs'] in (0,300,900):
            ref=fr[r['case_id'],SEEDS[0],'base',r['n_head_obs']]
            assert r['fields']==ref['fields']
            checks.append(check_metrics(r,ref,keys=SCORES))
    contrasts=[]
    for r in curve:
        nh=r['n_head_obs']
        if nh in (0,300,900):
            ref=next(x for x in means if x['mode']=='base' and x['heads']==nh)
            q=dict(heads=nh)
            for k in ['k_rmse','head_rmse','mf6_rmse','coverage95','qcoverage95']:
                q[k+'_single']=r[k];q[k+'_3seed']=ref[k];q[k+'_delta']=r[k]-ref[k]
            contrasts.append(q)
    publish('Fig4_overlap',contrasts)
    nk=[rec_from_sweep(x) for k in ['nested','discrepancy'] for x in data[k]]
    cs=[rec_from_sweep(x) for x in data['constant']]
    groups,bs,bc=pair_summary(nk)
    old=[r for r in rows('m3/nk_s8.csv') if r['scenario']=='pooled']
    for r in old:
        s=next(x for x in groups if x['mode']=='base' and x['n_k']==int(r['n_k_obs']) and x['rho']==float(r['rho']))
        check_metrics(dict(k_rmse_reduction_pct=s['k_reduction_pct'],head_rmse_reduction_pct=s['head_reduction_pct'],head_mse_skill=s['head_mse_skill']),r)
    for stem,q,perseed,percase,allfits in [('TableS8',groups,bs,bc,nk),('constant',*pair_summary(cs),cs)]:
        publish(stem,q);publish(stem+'_by_seed',perseed);publish(stem+'_by_case',percase);publish(stem+'_fits',allfits)
    sg=[rec_from_sweep(r) for r in data['sensitivity']]
    publish('FigS13_fits',sg)
    sens=publish('FigS13',summarize(sg,['setting','rho','lc','alpha','sigma_k','sigma_h'],SCORES,True))
    publish('FigS13_by_seed',summarize(sg,['setting','rho','lc','alpha','seed'],SCORES))
    publish('FigS13_by_case',summarize(sg,['setting','rho','lc','alpha','case_id'],SCORES))
    assert len(sens)==10 and all(r['n']==9 for r in sens)
    return dict(fig4=curve,fig4_overlap=contrasts,table_s8=groups,constant=pair_summary(cs)[0],fig_s13=sens,idw_control=means,
                max_3seed_delta=delta,max_same_seed_delta=max(checks),same_seed_overlaps=len(checks))
def paired():
    fits=js(P/'paired.json')
    assert len(index(fits,'case','seed','heads','mode'))==54
    for r in fits:
        q=physical_data(r['fit'],'frozen')
        r['mf6_at_mean_lnK']=q['mf6_rmse']
    cols='mf6_mean_rmse mf6_draw_rmse disc_rmse disc_pooled_rmse mf6_q95 mf6_g95 surrogate_mean_rmse surrogate_q95 surrogate_g95 mf6_at_mean_lnK'.split()
    publish('TableS9_fits',fits)
    pp=publish('TableS9',summarize(fits,['mode','heads'],cols,True))
    publish('TableS9_by_case',summarize(fits,['mode','heads','case'],cols))
    publish('TableS9_by_seed',summarize(fits,['mode','heads','seed'],cols))
    return dict(table_s9=pp)
if __name__=='__main__':
    for fn in sys.argv[1:] or ['benchmark','table2','table_s6','sweeps','paired']:
        result=globals()[fn]()
        write(T/f'group_{fn}.json',result);note(fn,'ok')
