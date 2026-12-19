"""Produce and check only the inference comparison and guide tables."""
from tables import *
from replay import rp,bb,inspect_chains,M1
import replay,physical,m1
import concurrent.futures as cf
from itertools import product
from guide_batch import SETTINGS,details,time_limit

def ensure(p):
    start=time.perf_counter()
    while not p.is_file():
        time_limit()
        if time.perf_counter()-start>1200:raise TimeoutError(p)
        time.sleep(.25)

def check_replay():
    replay.main(from_maps=True)
    raw=js(M1/'replay.json')
    assert len(raw['diagnostics'])==3
    for i in REPS:
        folder=M1/str(i)
        m1._read_svi(folder)
        m1._read_mcmc(folder,[m1._read_chain(folder,j) for j in range(4)])
    write(D/'checks/exit_replay.json',dict(cmd='replay_cpu.py + replay.py --from-maps',returncode=0))
    note('Source chains, exact seeded replay indices and saved maps checked.')
    return raw

def physical_one(p,i):
    v=npz(p)
    k=v['logk_mean'] if 'logk_mean' in v else v['lnK_mean']
    tag=f'{i}_{p.stem}'
    h,r=physical.launch(tag,i,k,'benchmark')
    r.update(fields=source(p),physical=f'physical/heads/benchmark/{tag}.npz',head_to_mf6_rmse=metrics(h,v['head_mean'])[0])
    truth=inputs(i)['head_true']
    if 'truth_head' in v:np.testing.assert_array_equal(v['truth_head'],truth)
    save(r['physical'],mf6_head=h,mf6_error=h-truth,logk_mean=k)
    assert r['normal_termination'] and r['min_k']>0 and np.isfinite(h).all()
    return r

def replay_checks(raw,records):
    phys={r['fields']:r for r in records}
    diag={d['case']:d for d in raw['diagnostics']}
    spread=[r for r in raw['spread'] if r['draws']==5000]
    sp=index(spread,'case','method','variable')
    allfits=[]
    for x in raw['results']:
        if x['method']=='SVI20':continue
        case=x['case'];key=x['method'];d=diag[case]
        p=phys[x['fields']];v=npz(x['fields']);q=npz(p['physical'])
        finite(v);finite(q)
        assert x['draws']==5000 and np.unique(v['draw_indices']).size==5000
        assert v['z'].shape==(5000,64) and v['k_points'].shape==(231,2) and v['head_points'].shape==(300,2)
        np.testing.assert_array_equal(q['logk_mean'],v['lnK_mean'])
        np.testing.assert_array_equal(q['mf6_error'],q['mf6_head']-v['truth_head'])
        assert metrics(v['truth_head'],q['mf6_head'])[0]==p['mf6_rmse']
        for field,truth in [('lnK',v['truth_logk']),('head',v['truth_head'])]:
            mu,sd,lo,hi,err,ab=(v[field+'_'+a] for a in ('mean','sd','q025','q975','error','abs_error'))
            assert all(a.shape==(150,150) for a in (mu,sd,lo,hi,err,ab))
            assert np.min(sd)>=0 and (lo<=hi).all()
            np.testing.assert_array_equal(err,mu-truth)
            np.testing.assert_array_equal(ab,np.abs(err))
            rm,r2=metrics(truth,mu)
            hits=((lo<=truth)&(truth<=hi))
            ghits=(ab<=1.96*sd)
            for name,num in [('rmse',rm),('r2',r2),('mean_sd',sd.mean()),('coverage95',hits.mean()),('gaussian_coverage95',ghits.mean())]:
                assert abs(x[field+'_'+name]-num)<1e-10,(case,key,field,name)
            row=sp[case,key,field]
            s=sd-sd.mean();e=ab-ab.mean()
            test_r=(s*e).sum()/math.sqrt((s*s).sum()*(e*e).sum())
            g=sd>=np.percentile(sd,90);a=ab>=np.percentile(ab,90)
            assert abs(row['r']-test_r)<1e-10
            assert row['jaccard']==(g&a).sum()/(g|a).sum()
            assert row['sd_cv']==sd.std()/sd.mean() and row['error_cv']==ab.std()/ab.mean()
        empirical=np.corrcoef(v['z'],rowvar=False)
        allfits.append(dict(**x,**{k:p[k] for k in ['mf6_rmse','mf6_r2','physical','head_to_mf6_rmse']},
            max_abs_latent_corr=0. if key=='SVI' else d['max_abs_corr'],
            max_abs_empirical_corr_replay_5000=float(np.max(abs(empirical[np.triu_indices(64,1)]))),
            latent_corr_source='diagonal guide' if key=='SVI' else 'all 8000 NUTS draws'))
    assert len(allfits)==6 and len(spread)==12
    publish('Table1_chunk2',allfits)
    publish('Table1',allfits)
    publish('FigS4',[{k:r[k] for k in ['case','method','lnK_MAE','head_MAE','high_K_Jaccard','mean_posterior_SD_lnK','median_posterior_SD_lnK','mean_95_interval_width_lnK']} for r in allfits])
    publish('Fig5_spread_5000',spread)
    publish('Fig5_spread_5000_means',summarize(spread,['method','variable'],['r','sd_cv','error_cv','jaccard']))
    publish('Table1_diagnostics',raw['diagnostics'])
    return allfits,spread

def guide_checks(g):
    assert len(g)==72
    missing=set(product(REPS,[11,22,33],['diagonal','fullrank'],SETTINGS))
    for r in g:
        k=(r['case'],r['seed'],r['guide'],(r['layout'],r['prior'],r['heads']))
        missing.remove(k)
        u=npz(r['fields']);finite(u)
        assert u['losses'].shape==(1500,) and u['z'].shape==(256,64)
        cov=u['covariance']
        assert cov.shape==(64,64) and np.linalg.eigvalsh(cov).min()>0
        if r['guide']=='diagonal':assert r['latent_abs_corr_offdiag_max']==0.
        else:assert 0<r['latent_abs_corr_offdiag_max']<1
        assert np.isclose(r['loss_last100_mean'],u['losses'][-100:].mean())
        f=inputs(r['case'],r['layout']=='table2')
        for name,key,truth in [('logk','logk_rmse',f['true']),('head','head_rmse_m',f['head_true'])]:
            assert u[name+'_mean'].shape==(150,150) and np.min(u[name+'_sd'])>=0
            np.testing.assert_array_equal(u[name+'_error'],u[name+'_mean']-truth)
            assert abs(metrics(truth,u[name+'_mean'])[0]-r[key])<1e-5
        assert abs((np.abs(u['logk_error'])<=1.9599639845*u['logk_sd']).mean()-r['coverage95_fraction'])<1.e-6
    assert not missing

def display(rows,columns):
    heads=[x[0] for x in columns]
    parts=['| '+' | '.join(heads)+' |','|'+'|'.join(['---']+['---:']*(len(heads)-1))+'|']
    for row in rows:
        data=[]
        for head,key,fmt in columns:
            x=row[key]
            data.append(format(x,fmt))
        parts.append('| '+' | '.join(data)+' |')
    return '\n'.join(parts)

def render(fits,spread,raw,warm,g=None,bycase=None):
    ident=[('Case','case',''),('Method','method','')]
    def cols(labels):return [(head,key,fmt) for head,key,fmt in labels]
    c1=ident+[(prefix+' '+suffix,k+'_'+label,fmt) for prefix,k in [('ln K','lnK'),('Head','head')] for suffix,label,fmt in
          [('RMSE','rmse','.5f'),('R²','r2','.5f'),('SD','mean_sd','.5f'),('ET95','coverage95','.2%'),('G95','gaussian_coverage95','.2%')]]
    c1+=[('MF6 RMSE','mf6_rmse','.5f'),('MF6 R²','mf6_r2','.5f'),('Max abs. ρ','max_abs_latent_corr','.5f'),('Max abs. sample r (5k)','max_abs_empirical_corr_replay_5000','.5f')]
    diag=[('Case','case',''),('Raw SVI (s)','svi_s','.3f'),('NUTS (s)','nuts_s','.3f'),('Raw speedup','speedup','.2f'),('Max split R̂','max_rhat','.6f'),('Min ESS','min_ess','.1f'),('Divergences','divergences',''),('Max abs. ρ','max_abs_corr','.5f')]
    sfields=[('Field','variable',''),('Pearson r','r','.5f'),('CV of SD','sd_cv','.5f'),('CV of absolute error','error_cv','.5f'),('Top 10% Jaccard','jaccard','.5f'),('Overlap','intersection',''),('Union','union','')]
    md=['# Chunk 2 · Posterior inference and guide comparisons',
        '## Table 1 · Matched 5,000-draw replay',
        'Each method uses 5,000 draws on all 22,500 cells per case. Head RMSE and mean posterior SD are in metres. ET95 is the empirical equal-tail interval, G95 uses the mean ± 1.96 SD. Both use uninflated posterior draws. MODFLOW 6 evaluates the conductivity field exp(mean ln K).',
        display(fits,c1),
        'The diagonal SVI guide has zero off-diagonal correlation by construction. NUTS correlations use all 8,000 retained draws. The last column separately gives finite-sample correlations for the matched 5,000-draw subsets.',
        '## Inference timing and NUTS diagnostics',
        display(raw['diagnostics'],diag)]
    if warm:
        md+=[f"Case 50 took {warm['raw_svi_wall_seconds']:.3f} s originally and {warm['warm_svi_wall_seconds']:.3f} s after 30 unmeasured warmup steps. The timed repeat reset the optimizer, variational parameters and random seed. Its samples were excluded from replay.",
             f"Total NUTS wall time was {warm['total_nuts_s']:.3f} s including chain warmup. Pooled speedup was {warm['pooled_raw_speedup']:.2f}× using {warm['total_raw_svi_s']:.3f} s of SVI and {warm['pooled_warm_speedup']:.2f}× using {warm['total_adjusted_svi_s']:.3f} s after replacing only Case 50. Replay and MODFLOW 6 are excluded."]
    md+=['## Figure 5 · Spatial spread and absolute error',
         'Pearson r compares posterior SD and absolute posterior-mean error across grid cells. CV uses the population SD divided by the mean. Each top set includes cells at or above its own 90th percentile.',
         display(spread,ident+sfields)]
    if g:
        gg=[('Layout','layout',''),('Prior','prior',''),('Heads','heads',''),('Guide','guide',''),('Fits','n','')]
        fields=[('ln K RMSE','logk_rmse','.5f'),('ln K R²','logk_r2','.5f'),('ln K SD','sd_mean','.5f'),('ln K G95','coverage95_fraction','.2%'),('Spread r','spread_error_r','.5f'),('Max abs. ρ','latent_abs_corr_offdiag_max','.5f'),('Head RMSE','head_rmse_m','.5f'),('Head R²','head_r2','.5f'),('Head SD','head_sd','.5f'),('Head ET95','head_qcoverage','.2%'),('Head G95','head_gcoverage','.2%'),('MF6 RMSE','mf6_rmse','.5f')]
        md+=['## Figure S8 and Section 3.3 · Diagonal and full-rank guides',
             'Each case uses three seeds (11, 22 and 33), 1,500 steps and 256 posterior head draws per fit. Conductivity moments are analytic. The table2 layout holds observation locations and basis fixed between IDW and learned priors. The common layout is the separate original IDW diagnostic. Zero heads denotes conditioning on conductivity alone.',
             '### Means over three cases and three seeds',display(g,gg+fields),
             '### Means over three seeds for each case',display(bycase,[('Case','case','')]+gg+fields)]
    md+=['## Limitations',
         'The 5,000-draw forward passes used the frozen forward150.pt on CPU. NUTS and timed SVI ran without another Python CUDA workload. Part of Case 160 overlapped CPU replay and the CPU affinity was adjusted during sampling. These wall times describe this run. The speedup with the Case 50 repeat is a sensitivity check, since Cases 105 and 160 retain their original times.']
    if g:md+=['Guide fits used the batched Pyro path with separate parameters and optimizer moments for each row. Batch timings are shared. Batched reductions can differ slightly from serial floating-point arithmetic.']
    local('Chunk2_results.md').write_text('\n\n'.join(md)+'\n',encoding='utf-8')
    
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    ensure(M1/'160'/'SVI_cpu.json')
    completed=[]
    for i in REPS:
        for key in ('SVI','NUTS'):
            p=M1/str(i)/(key+'_maps.npz')
            if not p.exists():continue
            v=npz(p)
            ph=physical_one(p,i)
            row=dict(case=i,method=key,draws=len(v['z']),mf6_rmse=ph['mf6_rmse'])
            for field,truth in [('lnK',v['truth_logk']),('head',v['truth_head'])]:
                grid=np.stack([v[field+'_'+k] for k in ('mean','sd','q025','q975')])
                row.update(bb.summarize(truth,grid,field))
                row.update({field+'_'+k:x for k,x in rp.spread(grid[0],grid[1],truth).items()})
            completed.append(row)
    table('checks/chunk2_preliminary.csv',completed)
    note('Waiting for matched replay')
    ensure(M1/'160'/'NUTS_cpu.json')
    raw=check_replay()
    with cf.ThreadPoolExecutor(max_workers=5) as pool:
        six=list(pool.map(lambda item:physical_one(*item),[(D/r['fields'],r['case']) for r in raw['results'] if r['draws']==5000]))
        fits,spread=replay_checks(raw,six)
        table(P/'benchmark_replay.csv',six)
        write(P/'benchmark_replay.json',six)
        warmfile=M1/'50'/'svi_warm_timing.json'
        warm=js(warmfile) if warmfile.exists() else None
        render(fits,spread,raw,warm)
        note('Six pairs of maps and MF6 at posterior means verified.')
        future={}
        paths={D/details(*setting,k)['fields']:REPS[k//6] for setting in SETTINGS for k in range(18)}
        while len(future)<72:
            for p,i in paths.items():
                if p not in future and p.with_suffix('.json').is_file():future[p]=pool.submit(physical_one,p,i)
            if warm is None and warmfile.exists():
                warm=js(warmfile)
                render(fits,spread,raw,warm)
            try:time_limit()
            except TimeoutError:
                partial=[]
                for path,fut in future.items():
                    line=js(path.with_suffix('.json'))[-1]
                    partial.append({**line,'mf6_rmse':fut.result()['mf6_rmse']})
                if partial:publish('guide_fits_completed',partial)
                note('Time budget, complete fits',len(partial))
                return
            time.sleep(.25)
        ensure(M1/'guide_fits.json')
        physicals=six+[future[D/r['fields']].result() for r in js(M1/'guide_fits.json') if r['step']==1500]
    assert len(physicals)==len({r['workspace'] for r in physicals})==78
    write(P/'benchmark.json',physicals)
    table(P/'benchmark.csv',physicals)
    results=benchmark()
    write(T/'group_benchmark.json',results)
    guide_checks(js(T/'FigS8_all.json'))
    warm=js(warmfile)
    assert math.isclose(warm['pooled_raw_speedup'],raw['pooled_speedup'])
    render(fits,spread,raw,warm,results['fig_s8'],js(T/'FigS8_by_case.json'))
    write('checks/mf6_exit_benchmark.json',dict(returncode=0,solves=len(physicals)))
    write('checks/chunk2_verified.json',dict(replay_pairs=6,draws=sum(r['draws'] for r in fits),grid=[150,150],spread_metrics=len(spread),
         diagnostics=raw['diagnostics'],time=warm,guides=72,steps=1500,guide_head_draws=256,mf6_normal_terminations=len(physicals),
         max_abs_budget_pct=max(abs(r['budget_pct']) for r in physicals),extreme_runs=sum(r['extreme_cells']>0 for r in physicals)))
    note('Chunk 2 verified')
if __name__=='__main__':run()
