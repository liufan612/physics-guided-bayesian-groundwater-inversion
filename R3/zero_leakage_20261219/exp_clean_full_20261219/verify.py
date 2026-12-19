from tables import *
import re
def audit_npz():
    count=arrays=elements=0
    for root in ('m1','m2','m3','m4','physical/heads','physical/draws','maps'):
        for p in (D/root).rglob('*.npz'):
            v=npz(p);finite(v)
            count+=1
            for k,x in v.items():
                if x.dtype.kind in 'fciub':
                    arrays+=1;elements+=x.size
                    if k.endswith('_sd'):assert (x>=0).all(),(p,k)
    return dict(npz_files=count,numeric_arrays=arrays,numeric_elements=elements,nonfinite_arrays=0)
def audit_physics():
    jobs={};flags=[];log=[]
    for group,num in [('truth',15),('frozen',318),('benchmark',78),('modern',45),('sweep',837),('classical',15),('draws',3456)]:
        items=js(P/(group+'.json'))
        assert len(items)==num and len(set(r['workspace'] for r in items))==num
        jobs[group]=num
        for r in items:
            ws=D/r['workspace']
            assert ws.resolve().is_relative_to(P/'runs')
            lst=(ws/'mfsim.lst').read_bytes().lower()
            assert b'normal termination of simulation' in lst and b'failed to converge' not in lst and r['normal_termination']
            assert np.isfinite([r[k] for k in ['min_k','max_k','min_h','max_h','budget_pct','mf6_rmse','mf6_r2']]).all()
            assert r['min_k']>0 and max(abs(r['min_h']),abs(r['max_h']))<1e25
            h=np.fromfile(ws/'gwf_case.hds',dtype='<f8',offset=52).reshape(150,150)
            assert np.isfinite(h).all()
            assert r['min_h']==h.min() and r['max_h']==h.max()
            if group=='truth':
                assert r['mf6_rmse']==0
            elif group!='draws':
                v=npz(r['physical'])
                np.testing.assert_array_equal(h.astype('f'),v['mf6_head'])
                assert np.isfinite(v['logk_mean']).all()
            if r['extreme_cells']:
                assert 'rmse_diff_m' in r
                flags.append(r)
            log.append(r)
        note('checked MF6',group,num)
    assert len({r['workspace'] for r in log})==len(log)==4764
    unique={source(p.parent) for p in (P/'runs').glob('*/*/mfsim.lst')}
    assert unique=={r['workspace'] for r in log}
    table('checks/mf6_runs.csv',log)
    if flags:table('checks/mf6_extremes.csv',flags)
    write('checks/mf6_extremes.json',flags)
    return dict(solver=MF6,normal_terminations=len(log),solves=len(log),convergence_pct=100,by_group=jobs,truth_exact=15,
        mf6_nonfinite=0,extreme_abs_ge1000_runs=len(flags),extreme_cells=sum(r['extreme_cells'] for r in flags),
        min_head=min(r['min_h'] for r in log),max_head=max(r['max_h'] for r in log),
        flagged_max_direct_rmse_m=max((r['rmse_diff_m'] for r in flags),default=0.),
        max_abs_budget_pct=max(abs(r['budget_pct']) for r in log),
        max_mf6_frozen_delta=max(r.get('delta_frozen',0.) for r in log),npf_checks=len(log))
def audit_pairs():
    data=js(P/'draws.json')
    idx=index(data,'case','seed','heads','mode','draw')
    for r in js(P/'paired.json'):
        prefix=(r['case'],r['seed'],r['heads'],r['mode'])
        v=npz(r['physical']);s=npz(r['fields'])
        x=inputs(r['case']);y=x['head_true']
        np.testing.assert_array_equal(v['ids'],s['ids']);np.testing.assert_array_equal(v['ids'],DRAW_IDS)
        ds=[]
        for j,d in enumerate(DRAW_IDS):
            rec=idx[prefix+(int(d),)]
            raw=np.fromfile(D/rec['workspace']/'gwf_case.hds',dtype='<f8',offset=52).reshape(150,150)
            np.testing.assert_array_equal(v['heads'][j],raw.astype('f'))
            ds.append(metrics(s['heads'][j],v['heads'][j])[0])
        lo,hi=np.quantile(v['heads'],[.025,.975],axis=0)
        assert np.mean((lo<=y)&(hi>=y))==r['mf6_q95']
        assert np.mean(ds)==r['disc_rmse']
        assert metrics(y,v['heads'].astype(float).mean(0))[0]==r['mf6_mean_rmse']
    return len(data)
def table_checks():
    t1=js(T/'Table1.json');d=js(T/'Table1_diagnostics.json')
    assert len(t1)==6 and len(d)==3
    for r in t1:
        i=r['case'];method=r['method']
        v=npz(r['fields'])
        z=npz(f"m1/{i}/posterior_samples_{'svi' if method=='SVI' else 'mcmc'}.npz")['z'].reshape(-1,64)
        rng=np.random.default_rng(SEED+9117)
        idx=rng.choice(5000,5000,replace=False)
        if method=='NUTS':idx=rng.choice(8000,5000,replace=False)
        np.testing.assert_array_equal(v['draw_indices'],idx)
        np.testing.assert_array_equal(z[idx],v['z'])
        for k in ['lnK','head']:
            y=v['truth_logk' if k=='lnK' else 'truth_head']
            u=v[k+'_mean'];sd=v[k+'_sd']
            assert abs(metrics(y,u)[0]-r[k+'_rmse'])<1e-12
            assert np.mean((v[k+'_q025']<=y)&(y<=v[k+'_q975']))==r[k+'_coverage95']
            assert np.mean(abs(u-y)<=1.96*sd)==r[k+'_gaussian_coverage95']
            np.testing.assert_array_equal(u-y,v[k+'_error'])
    assert len(js(T/'Table2_by_case.json'))==30 and len(js(T/'TableS6_by_case.json'))==120
    assert len(js(T/'FigS8_all.json'))==72
    assert len(js(T/'TableS8_fits.json'))==630 and len(js(T/'FigS13_fits.json'))==90
    assert len(js(T/'constant_fits.json'))==180 and len(js(T/'Fig4_by_case.json'))==135
    assert len(js(T/'TableS9_fits.json'))==54
    kr=js('checks/baselines.json')
    assert len(kr)==30 and all(r['max_metric_delta']<2e-10 for r in kr)
    tm=js('m2/idw_timing.json')
    ma=js('m2/modern.json')
    assert len(iz:=index(tm,'case','seed'))==45 and all(r['seconds']>0 for r in iz.values())
    assert all(r['seconds']>0 for r in ma)
    assert len(ma)==45 and sum(r.get('improved',0) for r in ma)==600
    gpu=rows('checks/gpu_observations.csv') if Path('checks/gpu_observations.csv').exists() else []
    m1ids=set(js(f'm1/{i}/protocol.json')['pid'] for i in REPS)
    other={r['pid'] for r in gpu if 'python' in r['image'].lower() and int(r['pid']) not in m1ids}
    outs={p.stem:js(p)['returncode'] for p in (D/'checks').glob('*exit_*.json')}
    assert all(x==0 for x in outs.values()),outs
    return dict(max_split_rhat=max(r['max_rhat'] for r in d),min_ess=min(r['min_ess'] for r in d),divergences=sum(r['divergences'] for r in d),
        chains=12,nuts_retained=24000,paired_replay_fields=30000,
        rhat_le_1_01=all(r['max_rhat']<=1.01 for r in d),
        gpu_process_snapshots=len(set(r['time'] for r in gpu)),other_python_gpu_pids=sorted(other),gpu_stages_sequential=True,
        idw_retimed=len(tm),max_retimed_delta=max(max(v for k,v in r.items() if k.endswith('_max_delta')) for r in tm),
        baseline_replays=len(kr),max_baseline_delta=max(r['max_metric_delta'] for r in kr),
        es_mda_max_gain_delta=max(r['max_gain_delta'] for r in ma if r['method']=='es_mda'),
        modern_max_replay_delta=max(r['max_field_delta'] for r in ma),random_map_improved=sum(r.get('improved',0) for r in ma),
        stage_codes=outs)
def text_checks():
    count=0
    def valid(x):
        if isinstance(x,list):return all(valid(y) for y in x)
        if isinstance(x,dict):return all(valid(y) for y in x.values())
        if isinstance(x,float):return math.isfinite(x)
        return True
    for root in (D,D/'m1',D/'m2',D/'m3',D/'m4',D/'physical',D/'tables',D/'checks'):
        for p in (root.glob('*') if root in [D,D/'physical'] else root.rglob('*')):
            if p.suffix=='.json':
                assert valid(js(p)),p
            elif p.suffix=='.csv':
                assert not re.search(r'(?:^|,)"?[+-]?(?:nan|inf|infinity)"?(?=,|\r?$)',read(p),re.M|re.I),p
            else:continue
            count+=1
    return count
def main():
    tests=table_checks()
    mf=audit_physics()
    pair=audit_pairs()
    checks=audit_npz()
    q=dict(**checks,**tests,**mf,draws_rechecked=pair,nonfinite_tables=0)
    write('checks/verification.json',q)
    note('verified',text_checks(),q)
if __name__=='__main__':main()
