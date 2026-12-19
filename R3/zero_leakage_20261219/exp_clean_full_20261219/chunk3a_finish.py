"""Finalize Chunk 3A once all per-method and physical results are durable."""
from tables import *
from chunk3a_s6 import finish
from chunk3a_report import report
def check_saved():
    sizes={'FigS8_guides':8,'FigS8_all':72,'FigS8_by_case':24,'TableS6_15cases':8,'TableS6_15cases_with_controls':10,
           'TableS6_by_case':120,'TableS6_fits':210,'TableS6_controls_fits':90,'TableS6_by_scenario':24,
           'Table2_complete':10,'Table2_full_rerun_c_9':9,'Table2_complete_by_case':30,'Table2_classical_dependency':12,
           'FigS16_fields':210,'constant_fits':180,'TableS6_case54_direct':6}
    for name,n in sizes.items():
        tab=rows(T/(name+'.csv'))
        assert len(tab)==len(js(T/(name+'.json')))==n,(name,len(tab))
        assert not any(str(v).lower() in ('nan','inf','-inf') for r in tab for v in r.values())
    idx=index(js(T/'TableS6_by_case.json'),'method','case')
    fits=js(T/'TableS6_fits.json')
    delta=[]
    for agg in js(T/'TableS6_15cases.json'):
        case=[idx[agg['method'],i] for i in TEST]
        for k in ('k_rmse','k_r2','head_rmse','head_r2','mf6_rmse','mf6_r2','seconds','coverage95','qcoverage95','head_cov'):
            if k not in agg:continue
            x=np.array([r[k] for r in case])
            delta.extend([abs(agg[k]-x.mean()),abs(agg[k+'_sd']-x.std(ddof=1))])
            for i in TEST:
                part=[r for r in fits if r['case']==i and r['method']==agg['method']]
                assert len(part)==agg['fits_per_case']
                if len(part)==3:assert {r['seed'] for r in part}==set(SEEDS)
                delta.append(abs(idx[agg['method'],i][k]-np.mean([r[k] for r in part])))
    assert max(delta)<1.e-10
    rows_=js(T/'Table2_complete_by_case.json')
    for a in js(T/'Table2_complete.json'):
        sub=[r for r in rows_ if r['method']==a['method']]
        assert {r['case'] for r in sub}==set(REPS)
        for k in ['k_rmse','k_r2','head_rmse','forward150_head_rmse','mf6_rmse']:
            assert abs(a[k]-np.mean([r[k] for r in sub]))<1e-12
    assert not (D/'m3').exists()
    idx_ms=index(js('m2/modern.json'),'case','method')
    assert set(idx_ms)==set(product(TEST,('es_mda','randomized_map','vidgp')))
    es=max(v['max_gain_delta'] for (i,m),v in idx_ms.items() if m=='es_mda')
    rm=sum(v['improved'] for (i,m),v in idx_ms.items() if m=='randomized_map')
    assert es<2.e-5 and rm==600
    for i in TEST:
        v=npz(idx_ms[i,'vidgp']['fields'])
        assert v['neg_elbo'].shape==(750,) and v['z'].shape==(200,64) and float(v['lr'])==.025
        assert (D/f'maps/FigS16/case_{i}.npz').is_file()
    gs=js(T/'FigS8_all.json')
    main=gs+fits+js(T/'TableS6_controls_fits.json')+rows_
    lookup={x['physical']:x for group in ('benchmark','frozen','constant','modern','classical') for x in js(P/(group+'.json'))}
    used=[lookup[r['physical']] for r in main]
    assert len(used)==len({r['workspace'] for r in used})==402
    assert all(x['normal_termination'] and x['fields']==r['fields'] and x['mf6_rmse']==r['mf6_rmse'] for x,r in zip(used,main))
    tm=js('m2/idw_timing.json')
    ret=dict(status='verified',completed_local=time.strftime('%Y-%m-%d %H:%M:%S'),counts=sizes,
        module3_started=False,guide_fits=72,guide_new=42,guide_seeds=[11,22,33],
        training_ids=TRAIN,heldout_ids=TEST,overlap=sorted(set(TRAIN)&set(TEST)),
        test_grid_cells=22500,constant_fits=180,idw_retimed=len(tm),archived_idw_replay_max=max(r['archived_draw_replay_max_delta'] for r in tm),
        refit_head_rmse_max_delta=max(r['head_rmse_abs_delta'] for r in tm),
        refit_lnK_rmse_max_delta=max(r['logk_rmse_abs_delta'] for r in tm),
        archive_common=30,es_cases=15,max_es_gain_delta=es,randomized_members_improved=rm,
        vidgp_cases=15,vi_steps=750,vi_backend='original Pyro Trace_ELBO',vi_lr=.025,
        vi_lr_clean_check=js('checks/chunk3a_vi_training_control.json')['min_last50_lr'],
        modern_replay_max=max(v['max_field_delta'] for v in idx_ms.values()),
        max_tableS6_aggregation_delta=max(delta),mf6_unique_reported_fits=len(used),mf6_normal=sum(bool(x['normal_termination']) for x in used),
        mf6_abs_max_budget_pct=max(abs(r['budget_pct']) for r in used),mf6_max_direct_difference_case54=max(x['max_abs_diff_m'] for x in js(T/'TableS6_case54_direct.json')),
        table2_forward150_devices={r['method']:r['forward150_device'] for r in js(T/'Table2_complete.json')},
        figure_bundles=15)
    write('checks/chunk3a_verified.json',ret)
    note('verified MF6 rows, aggregation and count checks',len(used),max(delta))
def waitfor(path):
    while not Path(path).exists():
        if (D/'checks/chunk3a_modern.json').exists() and js('checks/chunk3a_modern.json')['status']!='ok':raise RuntimeError('GPU status')
        if (D/'chunk3a_modern_mf6.err').stat().st_size>4:raise RuntimeError('MF6 log')
        time.sleep(.25)
if __name__=='__main__':
    if '--live' in sys.argv:
        waitfor('m2/modern.json')
        waitfor('physical/modern.json')
    if '--report' not in sys.argv:finish()
    if '--live' in sys.argv:
        while not (D/'checks/chunk3a_table2_gpu.json').exists() and (D/'chunk3a_t2_gpu.err').stat().st_size<5:time.sleep(.25)
    check_saved()
    report()
    note('Chunk 3A complete')
