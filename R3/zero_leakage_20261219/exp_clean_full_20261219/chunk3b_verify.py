"""Verification of committed results, with distinct accounting for shared solves and IMS retries."""
from verify import *
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

def solver_check(group):
    rr=js(P/(group+'.json'))
    if group=='draws':
        assert len(rr)==3456
        shared=[r for r in rr if r['shared_zero']]
        rr=[r for r in rr if not r['shared_zero']]
        assert len(shared)==576 and {r['workspace'] for r in shared}=={r['workspace'] for r in rr if r['heads']==0}
    assert len(rr)==len(set(x['workspace'] for x in rr))
    def check(r):
        p=D/r['workspace']
        assert p.resolve().is_relative_to(P/'runs') and r['normal_termination']
        text=(p/'mfsim.lst').read_bytes().lower()
        assert b'normal termination of simulation' in text and not any(t in text for t in [b'convergence failure',b'did not converge',b'failed to converge'])
        assert b'normal termination of simulation' in (p/'stdout.txt').read_bytes().lower()
        data=(p/'gwf_case.hds').read_bytes()
        h=np.frombuffer(data,dtype='<f8',offset=52).reshape(150,150)
        assert np.isfinite(h).all() and np.max(np.abs(h))<1e25
        for key in ('min_k','max_k','min_h','max_h','mf6_rmse','mf6_r2','budget_pct','solver_s'):assert math.isfinite(r[key])
        assert r['min_h']==h.min() and r['max_h']==h.max() and r['min_k']>0
        if group=='truth':
            assert r['mf6_rmse']==0
            np.testing.assert_array_equal(h.astype('f'),inputs(r['case'])['head_true'])
        elif group!='draws':
            v=npz(r['physical']);finite(v)
            np.testing.assert_array_equal(h.astype('f'),v['mf6_head'])
            if group=='sweep':
                a=np.fromstring(read(p/'gwf_case.npf').split('INTERNAL  FACTOR  1.0')[1].split('END')[0],sep=' ').reshape(150,150)
                np.testing.assert_allclose(a,np.exp(v['logk_mean']),rtol=1.e-6,atol=1.e-8)
        if r.get('retried'):
            first=D/r['first_attempt']
            assert b'simulation convergence failure' in (first/'mfsim.lst').read_bytes().lower()
            assert (p/'gwf_case.npf').read_bytes()==(first/'gwf_case.npf').read_bytes()
            assert (p/'gwf_case.ims').read_bytes().replace(b'\n  OUTER_MAXIMUM  250',b'').replace(b'\n  INNER_MAXIMUM  500',b'')==(first/'gwf_case.ims').read_bytes()
            assert r['max_abs_diff_m']<1.e-4 and r['rmse_diff_m']<1.e-5
            assert np.isfinite(np.fromfile(first/'gwf_case.hds',dtype='<f8',offset=52)).all()
        if r['extreme_cells']:assert 'rmse_diff_m' in r
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(check,rr,buffersize=12):pass
    note('solver check',group,len(rr))
    return rr

def solvers():
    log=[];ledger=[]
    for group,n in dict(truth=15,frozen=318,benchmark=78,classical=15,constant=180,modern=45,draws=2880,sweep=657).items():
        rr=solver_check(group);assert len(rr)==n
        log.extend(rr)
        retries=sum(bool(r.get('retried')) for r in rr)
        ledger.append(dict(group=group,distinct_final=n,normal=n,failed_initial=retries,attempts=n+retries,
             abs_budget_max_pct=max(abs(x['budget_pct']) for x in rr),min_head=min(x['min_h'] for x in rr),max_head=max(x['max_h'] for x in rr)))
    unique={r['workspace'] for r in log}
    retry=js(P/'sweep_retries.json')
    failed={r['first_attempt'] for r in retry}
    assert len(unique)==len(log)==4188 and not unique&failed
    assert {source(p.parent) for p in (P/'runs').glob('*/*/mfsim.lst')}==unique|failed
    assert len(failed)==len(retry)==sum(r['failed_initial'] for r in ledger)
    flags=[r for r in log if r['extreme_cells']];assert all(r['series']=='constant' and r['case']==54 for r in flags)
    cols='series case workspace normal_termination solver_s budget_pct min_k max_k min_h max_h mf6_rmse mf6_r2 extreme_cells'.split()
    table('checks/mf6_runs.csv',[{k:r[k] for k in cols} for r in log])
    table('checks/mf6_by_group.csv',ledger);table('checks/mf6_retries.csv',retry)
    write('checks/mf6_extremes.json',flags)
    return dict(by_group=ledger,solves=len(unique),normal_terminations=len(unique),convergence_pct=100,
                attempts=len(unique)+len(failed),failed_attempts=len(failed),retry_final_normal=len(retry),retry_details=retry,
                retry_max_abs_diff_m=max((r['max_abs_diff_m'] for r in retry),default=0),
                solver_nonfinite=0,truth_exact=15,extreme_abs_ge1000_runs=len(flags),extreme_cells=sum(r['extreme_cells'] for r in flags),
                max_abs_budget_pct=max(abs(r['budget_pct']) for r in log),head_cells=len(unique)*22500,
                max_mf6_frozen_delta=max(r.get('delta_frozen',0.) for r in log))

def main():
    q1=table_checks()
    note('table1 and earlier results',q1)
    q2=solvers()
    q3=audit_npz()
    assert len(js(T/'Table2_complete.json'))==10 and len(js(T/'TableS6_15cases.json'))==8
    assert all(r['draws']==5000 for r in js(T/'Table1.json'))
    s=js(T/'group_sweeps.json');p=js(T/'group_paired.json')
    nfiles={'Fig4_density_9pts':9,'TableS8_nk':7,'FigS13_sensitivity':10,'TableS9_mf6_64draws':6}
    for (key,n),r in zip(nfiles.items(),[s['fig4'],s['table_s8'],s['fig_s13'],p['table_s9']]):
        arr=rows(T/(key+'.csv'))
        assert n==len(arr)==len(r) and r==js(T/(key+'.json'))
        for a,b in zip(arr,r):
            assert a.keys()==b.keys()
            for k,v in b.items():
                assert a[k]!='' and (a[k]==v if isinstance(v,str) else math.isfinite(v) and float(a[k])==v)
    assert p['draws_rechecked']==3456 and p['n_unique']==2880
    assert s['fig4_overlap_n']==45 and s['fig4_max_delta']==0 and s['new_fits']==657
    assert s['shared_s13']==18 and len(list((D/'m3/fits').glob('*.npz')))==657
    assert js('checks/chunk3a_verified.json')['status']=='verified'
    note('checked',q3,text_checks())
    q=dict(**q1,**q2,**q3,table_rows=nfiles,nonfinite_tables=0,
       anchors=js('checks/chunk3b_frozen.json'),sweep_score_delta=s['saved_grid_metric_delta'],
       original_nk_aggregate_delta=s['original_aggregate_max_delta'],draws_rechecked=p['draws_rechecked'],
       unique_draws=p['n_unique'],shared_zero=p['shared_zero'],frozen_posterior_summary_max_delta=p['posterior_summary_max_delta'],
       fig4_n=135,fig4_reused=45,fig4_exact_delta=s['fig4_max_delta'],base_nk=540,base_nk_reused=90,
       eff_nk_new=45,sensitivity_n=90,sensitivity_shared=18,m3_new_fits=657,m3_new_mf6=3537)
    write('checks/verification.json',q)
    note('verification passed',q['solves'],q['failed_attempts'],q['retry_max_abs_diff_m'])
if __name__=='__main__':main()
