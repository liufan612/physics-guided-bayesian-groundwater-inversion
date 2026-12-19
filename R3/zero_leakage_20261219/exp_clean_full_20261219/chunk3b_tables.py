"""Module 3. Recompute metrics from frozen and fresh grids, then group by paired seed."""
from tables import *
ANCHORS=(0,300,900)
PROTO=W/'exp_rerun_tests/test2_discrepancy_likelihood/protocol.json'
COMMON_COLS=['k_rmse','k_r2','k_sd','coverage95_pct','qcoverage95_pct','head_rmse','head_r2','head_sd','head_cov','head_val_disc_cov','mf6_rmse','mf6_r2']
def mean(x):return float(np.mean(x,dtype='d'))
def by_seed_stats(items,keys):
    assert sorted(r['seed'] for r in items)==list(SEEDS)
    d={}
    for key in keys:
        x=[r[key] for r in items]
        d[key]=mean(x)
        d[key+'_seed_sd']=float(np.std(x,dtype='d',ddof=1))
    return d
def fieldscores(p,i):
    v=npz(p);finite(v)
    assert int(v['case_id'])==i and v['z'].shape==(200,64)
    ph=physical_index('frozen' if p.parent==OLD/'fits' else 'sweep')[source(p)]
    assert ph['normal_termination'] and ph['case']==i
    sol=npz(ph['physical']);finite(sol)
    np.testing.assert_array_equal(v['logk_mean'],sol['logk_mean'])
    f=inputs(i)
    out=grid_metrics(f,v)
    out['mf6_rmse'],out['mf6_r2']=metrics(f['head_true'],sol['mf6_head'])
    assert out['mf6_rmse']==ph['mf6_rmse'] and out['mf6_r2']==ph['mf6_r2']
    out['head_to_mf6_rmse']=metrics(sol['mf6_head'],v['head_mean'])[0]
    assert out['head_to_mf6_rmse']==ph['head_to_mf6_rmse']
    return v,ph,out
def frozen():
    ref={r['code']:r for r in rows(OLD/'synthetic_all_fits.csv')}
    full=js('tables/IDW_all_frozen.json')
    fx=index(full,'case','heads','seed','mode')
    assert len(fx)==270
    ledger=[]
    for i,nh,seed,mode in product(TEST,ANCHORS,SEEDS,('base','eff')):
        p=original(i,nh,seed,mode)
        v,ph,out=fieldscores(p,i)
        x=fx[i,nh,seed,mode]
        assert x['fields']==source(p) and ph['physical']==x['physical']
        archived=ref[p.stem]
        assert float(v['sigma'])==float(archived['sigma'])==(.3 if mode=='base' else EFF)
        assert int(v['fit_seed'])==int(archived['fit_seed'])==seed+37*i+nh
        assert int(archived['draws'])==200 and ph['delta_frozen']==0
        keys='k_rmse k_r2 k_sd coverage95 qcoverage95 head_rmse head_r2 head_cov mf6_rmse mf6_r2'.split()
        d=check_metrics(out,archived,keys)
        d2=check_metrics(out,x,SCORES)
        assert d==d2==0
        old=OLD/'synthetic_mf6'/p.stem
        new=D/ph['workspace']
        assert (old/'gwf_case.hds').read_bytes()==(new/'gwf_case.hds').read_bytes(),p
        assert b'normal termination' in (old/'mfsim.lst').read_bytes().lower()
        ledger.append(dict(case=i,heads=nh,seed=seed,mode=mode,fields=source(p),old_mf6=source(old),local_mf6=source(new),
                           exact_head_file=True,metric_max_abs=d,local_metric_max_abs=d2))
    table('checks/chunk3b_frozen.csv',ledger)
    a=js(C/'c3_sensitivity_and_nk/protocol.json')
    b=js(PROTO)
    assert a['grid']==[list(x) for x in GRID] and a['nk']==list(NK) and a['nh']==list(HEADS) and a['rho']==list(RHOS)
    assert a['steps']==b['steps']==500 and a['lr']==.035 and a['draws']==b['draws']==200 and a['seeds']==b['seeds']==list(SEEDS)
    assert b['mf6_draw_indices']==DRAW_IDS.tolist() and b['ids']==TEST and b['sigma_h']==.3 and b['sigma_lnK']==a['sigma_k']==.2
    assert len(set(DRAW_IDS))==64
    assert not set(FZ['T'])&set(TEST) and not set(FZ['F'])&set(FZ['V'])
    assert len(FZ['F'])==120 and len(FZ['V'])==30 and len(FZ['T'])==150
    check=dict(checked=len(ledger),hds_binary_equal=sum(x['exact_head_file'] for x in ledger),
               max_abs_metric_delta=max(x['metric_max_abs'] for x in ledger),grid_unique=len(GRID),
               anchor_base_rows=sum(x['mode']=='base' for x in ledger),fit_ids=len(TRAIN),held_out=len(TEST),
               overlap=len(set(FZ['T'])&set(TEST)),draw_indices_verified=len(DRAW_IDS))
    write('checks/chunk3b_frozen.json',check);note('anchors',check)

def curve_stats(items,zero):
    assert len(items)==len(zero)==15
    assert [x['case_id'] for x in items]==[x['case_id'] for x in zero]==TEST
    out={k:mean([x[k] for x in items]) for k in COMMON_COLS}
    for key in ['head','mf6']:
        out[key+'_mse_skill']=1-mean([x[key+'_rmse']**2 for x in items])/mean([x[key+'_rmse']**2 for x in zero])
    return out

def density(data):
    fx=index(js('tables/IDW_all_frozen.json'),'case','heads','seed','mode')
    assert js('checks/chunk3b_frozen.json')['hds_binary_equal']==270
    main=index(data,'case_id','n_head_obs')
    assert len(main)==135
    deltas=[]
    for i,nh in product(TEST,DENSITIES):
        r=main[i,nh]
        assert (r['seed'],r['n_k_obs'],r['rho'],r['mode'],r['lc'],r['alpha'])==(SEEDS[0],231,.18,'base',12,1.)
        if nh in ANCHORS:
            old=fx[i,nh,SEEDS[0],'base']
            assert r['fields']==old['fields'] and r['physical']==old['physical']
            deltas.append(check_metrics(r,old,SCORES))
        else:assert r['origin']=='new'
    assert len(deltas)==45 and max(deltas)==0
    assert len(set(x['physical'] for x in data))==135
    publish('Fig4_by_case',data)
    perseed=[];paired=[];curve=[]
    for nh in DENSITIES:
        stats=curve_stats([main[i,nh] for i in TEST],[main[i,0] for i in TEST])
        x=dict(n_head_obs=nh,seed=SEEDS[0],n_cases=15,n_k_obs=231,rho=.18,sigma_h=.30,sigma_k=.20,draws=200,**stats)
        if nh in ANCHORS:
            for seed in SEEDS:
                def group(n):return [dict(case_id=i,**fx[i,n,seed,'base']) for i in TEST]
                row=curve_stats(group(nh),group(0))
                if seed==SEEDS[0]:assert stats==row
                perseed.append(dict(n_head_obs=nh,seed=seed,n_cases=15,**row))
            avg=by_seed_stats(perseed[-3:],stats)
            paired.append(dict(n_head_obs=nh,n_cases=15,n_seeds=3,**avg))
            frozen_avg=next(r for r in js('tables/IDW_3seed.json') if r['mode']=='base' and r['heads']==nh)
            check_metrics(avg,frozen_avg,keys=sorted(set(avg)&set(frozen_avg)))
        x['n_paired_seeds']=3 if nh in ANCHORS else 0
        for k in stats:
            x[k+'_3seed_mean']=avg[k] if nh in ANCHORS else '—'
            x[k+'_3seed_sd']=avg[k+'_seed_sd'] if nh in ANCHORS else '—'
        curve.append(x)
    publish('Fig4_by_seed',perseed);publish('Fig4_3seed',paired)
    publish('Fig4_density_9pts',curve)
    return dict(fig4=curve,fig4_3seed=paired,fig4_overlap_n=len(deltas),fig4_max_delta=max(deltas))

def group_three(fits,labels,keys,prefix):
    # Compute case means within seed, then SD across the three paired estimates.
    bs=summarize(fits,labels+['seed'],keys)
    bc=summarize(fits,labels+['case'],keys)
    assert all(x['n']==3 for x in bs+bc)
    publish(prefix+'_by_seed',bs);publish(prefix+'_by_case',bc)
    grouped=defaultdict(list)
    for r in bs:grouped[tuple(r[k] for k in labels)].append(r)
    result=[]
    for lbl,items in grouped.items():
        avg=by_seed_stats(items,keys)
        check_metrics(avg,{k:mean([r[k] for r in fits if tuple(r[c] for c in labels)==lbl]) for k in keys},keys)
        result.append(dict(zip(labels,lbl),n_cases=3,n_seeds=3,n_fits=9,**avg))
    return result

def paired64():
    import verify
    recs=js(P/'paired.json')
    all_draws=js(P/'draws.json')
    assert len(index(recs,'case','mode','heads','seed'))==54
    assert len({r['workspace'] for r in all_draws})==2880
    assert sum(r['shared_zero'] for r in all_draws)==576
    assert verify.audit_pairs()==3456
    keys=['surrogate_mean_rmse','mf6_mean_rmse','mf6_at_mean_lnK','disc_rmse','disc_pooled_rmse','mf6_q95_pct',
          'surrogate_draw_rmse','mf6_draw_rmse','mf6_q95','mf6_g95','surrogate_q95','surrogate_g95']
    for x in recs:
        i,s,nh,m=(x[k] for k in ('case','seed','heads','mode'))
        assert i in REPS and s in SEEDS and nh in ANCHORS and m in ['base','eff']
        assert x['draws']==64 and x['max_delta']==0 and x['shared_zero']==(m=='eff' and not nh)
        assert x['fit']==source(original(i,nh,s,m))
        v=npz(x['fields']);mf=npz(x['physical']);f=npz(x['fit'])
        assert float(v['sigma'])==float(f['sigma'])==(.3 if m=='base' else EFF)
        np.testing.assert_array_equal(v['z'],f['z'][DRAW_IDS])
        ph=physical_index('frozen')[x['fit']]
        x.update(sigma_h=float(v['sigma']),mf6_at_mean_lnK=ph['mf6_rmse'],mf6_q95_pct=100*x['mf6_q95'],
                 mean_lnK_physical=ph['physical'])
        y=inputs(i)['head_true']
        np.testing.assert_array_equal(mf['truth_head'],y)
        np.testing.assert_array_equal(f['logk_mean'],npz(ph['physical'])['logk_mean'])
        for name,h in [('mf6',mf['heads']),('surrogate',v['heads'])]:
            d=h.astype('d')-y
            np.testing.assert_allclose(x[name+'_draw_rmse'],np.sqrt(np.mean(d*d,axis=(1,2))).mean(),rtol=0,atol=1.e-13)
            assert x[name+'_mean_rmse']==metrics(y,h.mean(axis=0,dtype='d'))[0]
        assert x['disc_pooled_rmse']==metrics(mf['heads'],v['heads'])[0]
    publish('TableS9_fits',recs)
    result=group_three(recs,['mode','heads','sigma_h','draws'],keys,'TableS9')
    result.sort(key=lambda r:(r['mode'],r['heads']))
    assert len(result)==6
    for key in keys:assert result[0][key]==result[3][key]
    publish('TableS9_mf6_64draws',result)
    q=dict(table_s9=result,n_logical=3456,n_unique=2880,shared_zero=576,draws_rechecked=3456,unique_fits=45,
           paired_fit_rows=54,draw_ids=DRAW_IDS,posterior_summary_max_delta=max(x['max_delta'] for x in recs))
    write(T/'group_paired.json',q)
    note('Table S9',len(result),'exact shared zero',q['shared_zero'])
    return q

def nested(recs):
    _,bs,bc=pair_summary(recs)
    assert len(bs)==21 and len(bc)==105
    by=defaultdict(list)
    for x in bs:by[x['mode'],x['n_k'],x['rho']].append(x)
    def rename(k):
        return {'n_k':'n_k_obs','k_reduction_pct':'k_rmse_reduction_pct','head_reduction_pct':'head_rmse_reduction_pct',
                'mf6_reduction_pct':'mf6_rmse_reduction_pct'}.get(k,k)
    def label(r):
        d={rename(k):v for k,v in r.items()}
        for nh in HEADS:
            for met in ('coverage95','qcoverage95'):
                d[met+'_pct_'+str(nh)]=100*d[met+'_'+str(nh)]
        return d
    idx=index(recs,'mode','n_k_obs','rho','case_id','seed','n_head_obs')
    for i,s in product(TEST,SEEDS):
        a,b=[idx[m,40,1.,i,s,0] for m in ['base','eff']]
        assert b['origin']=='same_K_only' and a['fields']==b['fields'] and a['physical']==b['physical']
        assert all(a[k]==b[k] for k in SCORES)
    out=[];data=[]
    for (mode,nk,rho),group in sorted(by.items(),key=lambda pair:(pair[0][0],pair[0][2],pair[0][1])):
        parts=[label(x) for x in group];data.extend(parts)
        keys=[k for k in parts[0] if k not in ['mode','n_k_obs','rho','seed']]
        row=dict(mode=mode,n_k_obs=nk,rho=rho,sigma_k=.2,sigma_h=.3 if mode=='base' else EFF,
                 n_cases=15,n_seeds=3,n_pairs=45,**by_seed_stats(parts,keys))
        cases=[x for x in bc if (x['mode'],x['n_k'],x['rho'])==(mode,nk,rho)]
        assert len(cases)==15
        for name in ['k','head','mf6']:
            row[name+'_improved_cases']=sum(x[name+'_rmse_300']<x[name+'_rmse_0'] for x in cases)
            row[name+'_improved_pairs']=sum(idx[mode,nk,rho,i,s,300][name+'_rmse']<idx[mode,nk,rho,i,s,0][name+'_rmse'] for i,s in product(TEST,SEEDS))
        out.append(row)
    chk=[]
    for ref in rows('m3/nk_s8.csv'):
        if ref['scenario']=='pooled':
            match=next(x for x in out if x['mode']=='base' and x['rho']==float(ref['rho']) and x['n_k_obs']==int(ref['n_k_obs']))
            chk.append(check_metrics(match,ref))
    assert len(chk)==6
    publish('TableS8_fits',recs);publish('TableS8_by_seed',data);publish('TableS8_by_case',[label(x) for x in bc])
    publish('TableS8_nk',out)
    sparse=[x for x in out if x['rho']==1. and x['n_k_obs']==40]
    b,e=sparse
    assert b['k_rmse_0']==e['k_rmse_0'] and b['mode']=='base' and e['mode']=='eff'
    diffs=[]
    for k in ['k','head','mf6']:
        key=k+'_rmse_reduction_pct'
        vals=[]
        for s in SEEDS:
            v=[x[key] for x in data if x['rho']==1. and x['n_k_obs']==40 and x['seed']==s]
            assert len(v)==2
            vals.append(v[1]-v[0])
        diffs.append(dict(metric=k,baseline_reduction_pct=b[key],eff_reduction_pct=e[key],
                          eff_minus_base_pp=mean(vals),eff_minus_base_pp_seed_sd=np.std(vals,ddof=1),
                          reversed=int(b[key]<0<e[key]),base_improved_cases=b[k+'_improved_cases'],eff_improved_cases=e[k+'_improved_cases']))
    publish('TableS8_sparse_paired',diffs)
    return dict(table_s8=out,sparse_paired=diffs,original_aggregate_max_delta=max(chk))

def sensitivity(data,nk):
    common=index(nk,'case_id','seed','n_k_obs','rho','n_head_obs')
    labels=['setting','rho','lc','alpha','sigma_k','sigma_h','n_head_obs','n_k_obs']
    keys=COMMON_COLS+['coverage95','qcoverage95','width95','qwidth95','head_to_mf6_rmse']
    idx=index(data,'case_id','seed','setting')
    shared=0
    for (name,rho,lc,alpha),i,s in product(GRID,REPS,SEEDS):
        x=idx[i,s,name]
        assert [x[k] for k in labels]==[name,rho,lc,alpha,.2*alpha,.30*alpha,300,231]
        assert x['mode']=='base'
        if rho in RHOS and lc==12 and alpha==1:
            r=common[i,s,231,rho,300]
            assert r['fields']==x['fields'] and r['physical']==x['physical']
            shared+=1
    assert len(idx)==90 and shared==18
    publish('FigS13_fits',data)
    trials=group_three([dict(case=x['case_id'],**x) for x in data],labels,keys,'FigS13')
    assert len(trials)==10 and [x['setting'] for x in trials]==[g[0] for g in GRID]
    publish('FigS13_sensitivity',trials)
    return dict(fig_s13=trials,shared_s13=shared)

def sweeps():
    results=js('m3/sweep.json')
    assert {k:len(v) for k,v in results.items()}==dict(density=135,nested=540,discrepancy=90,sensitivity=90)
    checked={};maxdelta=0
    for group,records in results.items():
        for r in records:
            i=r['case_id'];nk=r['n_k_obs'];nh=r['n_head_obs'];s=r['seed']
            assert i in TEST and s in SEEDS and r['fit_seed']==s+37*i+nh
            assert (r['prior'],r['steps'],r['draws'],r['lr'],r['rank'],r['cells'])==('idw',500,200,.035,64,22500)
            assert r['sigma_h']==(.3 if r['mode']=='base' else EFF)*r['alpha'] and r['sigma_k']==.2*r['alpha']
            if group=='discrepancy':assert r['mode']=='eff' and (nk,r['rho'])==(40,1.)
            else:assert r['mode']=='base'
            if r['origin']=='frozen':assert r['fields']==source(original(i,nh,s,'base'))
            if r['fields'] not in checked:
                v,ph,score=fieldscores(D/r['fields'] if r['origin']!='frozen' else original(i,nh,s),i)
                assert int(v['fit_seed'])==r['fit_seed'] and float(v['seconds'])>0
                if r['origin']!='frozen':
                    assert (int(v['n_k']),int(v['n_h']),float(v['rho']),float(v['alpha']),int(v['lc']))==(nk,nh,r['rho'],r['alpha'],r['lc'])
                    assert float(v['sigma_h'])==r['sigma_h'] and float(v['sigma_k'])==r['sigma_k']
                checked[r['fields']]=(ph,score)
            ph,score=checked[r['fields']]
            maxdelta=max(maxdelta,check_metrics(score,r))
            r.update(**{k:ph[k] for k in ('physical','mf6_rmse','mf6_r2','head_to_mf6_rmse','extreme_cells','solver_s','workspace')})
    assert maxdelta==0 and len(checked)==657+90+15
    assert len({r['fields'] for rr in results.values() for r in rr if r['origin']=='new'})==657
    assert sum(r['origin']=='frozen' for r in results['nested'])==90
    assert sum(r['origin']=='new' for r in results['discrepancy'])==45
    out=dict(**density(results['density']),**nested(results['nested']+results['discrepancy']),
             **sensitivity(results['sensitivity'],results['nested']),
             sweep_fields_distinct=len(checked),new_fits=657,saved_grid_metric_delta=maxdelta)
    write(T/'group_sweeps.json',out)
    note('recomputed',len(checked),'max delta',maxdelta,'S8 original delta',out['original_aggregate_max_delta'])
    for row in out['sparse_paired']:note('sparse',row)

if __name__=='__main__':
    for func in (sys.argv[1:] or ['frozen','paired64','sweeps']):
        {'frozen':frozen,'paired64':paired64,'sweeps':sweeps}[func]()
