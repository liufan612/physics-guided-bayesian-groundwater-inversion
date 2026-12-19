from paths import *
import pandas as pd
def frame_rows(df):return json.loads(df.to_json(orient='records',double_precision=15))
def archive():
    vdir=W/'exp_vidgp_picd'
    ans=[]
    for method in ['kldnn','vidgp','picd']:
        top=KL if method=='kldnn' else vdir
        source=top/('kldnn_3cases.csv' if method=='kldnn' else 'verified_fits.csv')
        res=[r for r in rows(source) if r['layout']=='figure8_learned' and r['method_id']==method]
        assert [int(r['case_id']) for r in res]==list(REPS)
        for r in res:
            cid=int(r['case_id'])
            truth=npz(AC/f'block_c_inputs/figure8_learned/input_{cid:04d}.npz')
            fit=npz(top/r['fields'])
            if method=='kldnn':np.testing.assert_array_equal(fit['prior_mean'],truth['learned'])
            physical=npz(top/r.get('physical_fields',r['fields']))
            np.testing.assert_array_equal(physical['logk_mean'],fit['logk_mean'])
            record=dict(method=method,case=cid)
            for k,ref,val in [('k',truth['true'],fit['logk_mean']),('head',truth['head_true'],fit['head_mean']),('mf6',truth['head_true'],physical['mf6_head'])]:
                rm,r2=metrics(ref,val)
                np.testing.assert_allclose([rm,r2],[float(r[k+'_rmse']),float(r[k+'_r2'])],atol=1e-9,rtol=0)
                record[k+'_rmse']=rm;record[k+'_r2']=r2
            if method!='picd':
                hit=(abs(fit['logk_mean'].astype(float)-truth['true'])<=1.96*fit['logk_sd'].astype(float)).mean()
                assert abs(hit*100-float(r['coverage95_pct']))<1e-7
                record['coverage95']=hit
            ans.append(record)
    return pd.DataFrame(ans)
cols=['k_rmse','k_r2','coverage95','qcoverage95','head_rmse','head_r2','head_cov','head_disc_cov','head_val_disc_cov','head_obs_cov','mf6_rmse','mf6_r2','surrogate_mf6','k_sd']
def verify(df,physical):
    assert not df.code.duplicated().any() and not physical.code.duplicated().any()
    joined=df.merge(physical,on=['code','case'],validate='one_to_one')
    assert len(joined)==len(df)
    results=[];f=js('frozen.json')
    for (layout,cid),g in joined.groupby(['layout','case']):
        inp=npz(AC/('block_a_inputs' if layout=='idw' else 'block_c_inputs/figure8_learned')/f'input_{cid:04d}.npz')
        kt,ht=inp['true'].astype(float),inp['head_true'].astype(float)
        for r in g.itertuples():
            v=npz(D/f'fits/{r.code}.npz')
            sig=.3 if r.mode=='base' else f['sigma_eff']
            assert int(v['fit_seed'])==r.fit_seed and abs(float(v['sigma'])-sig)<1e-14
            if r.layout=='idw':
                assert r.fit_seed==r.seed+37*cid+r.heads and v['z'].shape==(200,64)
                if r.heads==0 and r.mode=='eff':
                    orig=npz(D/('fits/'+r.code.replace('_eff_','_base_')+'.npz'))
                    for k in ['logk_mean','head_mean','z','head_sd','logk_sd']:np.testing.assert_array_equal(orig[k],v[k])
            else:
                seed=SEED+10*cid+231+300+1 if r.method=='joint_svi' else SEEDS[0]+cid*37+300+400000+dict(es_mda=200000,randomized_map=300000,kldnn=300000,vidgp=500000,picd=600000)[r.method]
                assert seed==r.fit_seed
            hds=D/'synthetic_mf6'/r.code/'gwf_case.hds'
            assert hds.stat().st_size==52+8*22500
            mh=np.fromfile(hds,offset=52,dtype='<f8').reshape(150,150).astype('f')
            val=[*metrics(kt,v['logk_mean']),*metrics(ht,v['head_mean']),*metrics(ht,mh)]
            np.testing.assert_allclose(val,[r.k_rmse,r.k_r2,r.head_rmse,r.head_r2,r.mf6_rmse,r.mf6_r2],atol=1e-12,rtol=0)
            if r.method!='picd':
                hits=abs(kt-v['logk_mean'])<=1.96*v['logk_sd'].astype(float)
                q=(v['q025']<=kt)&(v['q975']>=kt)
                assert hits.sum()==r.hits95 and q.sum()==r.qhits95 and abs(hits.mean()-r.coverage95)<1e-12
                def cov(s):return np.mean(abs(ht-v['head_mean'])<=1.96*np.sqrt(s*s+v['head_sd'].astype(float)**2))
                np.testing.assert_allclose([r.head_cov,r.head_disc_cov,r.head_obs_cov,r.head_val_disc_cov],
                    [cov(0),cov(r.disc),cov(sig),cov(f['sigma_disc_val'])],atol=1e-12,rtol=0)
            results.append(dict(code=r.code,surrogate_mf6=metrics(mh,v['head_mean'])[0]))
    return joined.merge(pd.DataFrame(results),on='code',validate='one_to_one')
def grouped(df,keys):
    return df.groupby(keys,as_index=False,sort=True,dropna=False)[cols].mean()
def main(preview=False):
    ph=pd.read_csv('physical.csv',float_precision='round_trip')
    truths=ph[ph.code.str.startswith('truth_')]
    assert len(truths)==15 and truths.mf6_rmse.max()==0.
    idw=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in sorted(D.glob('idw*.csv'))])
    assert len(idw)==360
    checks=archive();old=checks.groupby('method',as_index=False).mean().drop(columns='case')
    if not preview:
        t2=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in ['table2.csv','extra.csv']])
        assert len(t2)==36 and t2.groupby(['method','mode']).size().eq(3).all()
        assert len(ph)==411
        allfits=verify(pd.concat([idw,t2]),ph)
    else:allfits=verify(idw,ph)
    new=allfits[allfits.layout=='idw'].copy()
    keys=['n_train','mode','heads']
    assert new.groupby(keys).size().eq(45).all() and len(new.groupby(keys))==8
    for _,g in new.groupby(keys):
        assert sorted(zip(g['case'],g.seed))==[(cid,seed) for cid in TEST for seed in SEEDS]
    byseed=grouped(new,keys+['seed']);bycase=grouped(new,keys+['case'])
    overall=grouped(new,keys)
    np.testing.assert_allclose(overall[cols],grouped(byseed,keys)[cols],atol=1e-12,rtol=0)
    np.testing.assert_allclose(overall[cols],grouped(bycase,keys)[cols],atol=1e-12,rtol=0)
    print(overall[['n_train','mode','heads','k_rmse','k_r2','coverage95','head_rmse','head_cov','head_disc_cov','head_val_disc_cov','head_obs_cov','mf6_rmse']].to_string(index=False))
    contrasts=[]
    for n,nh in [(150,0),(150,300),(150,900),(120,300)]:
        sub=bycase[(bycase.n_train==n)&(bycase.heads==nh)]
        delta=sub[sub['mode']=='eff'].set_index('case')[cols]-sub[sub['mode']=='base'].set_index('case')[cols]
        for name in ('k_rmse','head_rmse','mf6_rmse','coverage95'):
            dif=delta[name].to_numpy()
            contrasts.append(dict(n_train=n,heads=nh,metric=name,mean_diff=dif.mean(),median_diff=np.median(dif),sd=dif.std(ddof=1),improved_cases=int((dif*(1 if name=='coverage95' else -1)>0).sum()),n=15))
    print(pd.DataFrame(contrasts).to_string(index=False))
    if preview:return
    T=allfits[allfits.layout!='idw'].copy();G=grouped(T,['mode','method'])
    print(G[['mode','method','k_rmse','k_r2','coverage95','head_rmse','mf6_rmse']].to_string(index=False))
    for name,frame in [('all_fits',allfits),('by_seed',byseed),('by_case',bycase),('means',overall),('table2_all',T),('table2_means',G),('archived_cases',checks)]:
        frame.to_csv(f'synthetic_{name}.csv',index=False)
    table('synthetic_changes.csv',contrasts)
    assert ph.max_abs_diff_m.max()<.01
    write('synthetic.json',dict(idw=frame_rows(overall),by_seed=frame_rows(byseed),by_case=frame_rows(bycase),
        paired_eff_minus_base=contrasts,table2=frame_rows(G),table2_cases=frame_rows(T),archived=frame_rows(old),archived_cases=frame_rows(checks),
        checks=js('table2_checks.json'),n_physical=len(ph),max_abs_direct_m=ph.max_abs_diff_m.max(),max_abs_truth_m=truths.mf6_rmse.max(),
        max_rmse_direct_m=ph.rmse_diff_m.max(),range_m=[ph.min_head.min(),ph.max_head.max()],extreme_runs=int(((ph.min_head<=-1000)|(ph.max_head>=1000)).sum())))
if __name__=='__main__':main('--preview' in sys.argv)

