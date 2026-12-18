"""Recompute equal-weight and paired summaries. This script does not launch new fits."""
from common import *
import numpy as np, pandas as pd
heads=[0,300,900]
seeds=[20260927,20260928,20260929]
def records(df):
    return df.to_dict('records')
def read_csv(path):
    return pd.read_csv(path,float_precision='round_trip')
def export(out,df):
    df.to_csv(out,index=False,encoding='utf-8-sig')
    return records(df)
def trajectory():
    detail=read(T1/'forward.json')
    hist={'epoch96':DATA/'metrics/surrogate_history.csv'}
    hist.update({r['name']:T1/r['name']/'history.csv' for r in detail['runs']})
    dyn={}
    for name,path in hist.items():
        h=read_csv(path).set_index('epoch')
        assert list(h.index)==list(range(1,221))
        changes=h.eval_rmse.diff()
        i=int(changes.idxmax())
        dyn[name]=dict(max_jump_epoch=i,pre_m=h.loc[i-1,'eval_rmse'],post_m=h.loc[i,'eval_rmse'],change_m=changes[i],
            specific={str(t):float(h.loc[t,'eval_rmse']) for t in [1,20,21,100,101,120,121,129,130,220]},
            post101_median_m=float(h.eval_rmse.loc[101:].median()),post101_max_m=float(h.eval_rmse.loc[101:].max()))
        if name!='epoch96':
            np.testing.assert_allclose(h.composite,h.eval_rmse+.0005*h.eval_pde+.2*h.eval_bc,rtol=1e-10)
            expected=np.ones(220) if name=='joint_from_ep1' else .5-.5*np.cos(np.pi*np.clip((np.arange(1,221)-20)/80,0,1))
            np.testing.assert_allclose(h.factor,expected,atol=1e-12)
            best=next(r for r in detail['runs'] if r['name']==name)
            for m in ['composite','eval_rmse']:
                assert h.loc[101:,m].idxmin()==best[m]['epoch']
            best['global_min_rmse']=h.loc[h.eval_rmse.idxmin()].to_dict()|dict(epoch=int(h.eval_rmse.idxmin()))
    winning=read(T1/'selection.json')
    assert winning['name']==min(detail['runs'][:2],key=lambda a:a['composite']['composite'])['name']
    detail.update(trajectories=dyn,selected=winning,training=read(T1/'config.json'))
    return detail
def physical(extra=False):
    base=(T2 if extra else T1)/'mf6'
    n=72 if extra else 81
    df=read_csv(base/'fits.csv')
    dd=read_csv(base/'draws.csv')
    group=['model','case','heads','seed']
    assert not df.duplicated(group).any() and len(df)==n
    assert len(dd)==n*64 and dd.groupby(group).draw.nunique().eq(64).all()
    assert set(df['case'])=={50,105,160} and df.draws.eq(64).all()
    delta=dd.groupby(group).discrepancy_m.mean()-df.set_index(group).disc_rmse
    assert abs(delta).max()<1e-12
    if not extra: assert df[df.heads==0].groupby(['case','seed']).mf6_rmse.std().max()<1e-7
    cols=[k for k in df.columns if k not in group+['draws']]
    pc=df.groupby(['model','heads','case'],as_index=False)[cols].mean()
    agg=pc.groupby(['model','heads'],as_index=False)[cols].mean()
    return dict(truth_checks=read(base/'truth_checks.json'),runs=len(df),draws=len(dd),mf6_at_mean_solves=len(df),
                groups=export(base/'summary.csv',agg),per_case=export(base/'by_case.csv',pc))
def synthetic(partial=False):
    protocol=read(T2/'protocol.json')
    dirs=[T1/cname for cname in ('epoch96_d00',protocol['selected']+'_d00','hard_dynamic_ramp_d00')]
    dirs.extend(T2/(m+'_d'+s) for m in ['epoch96',protocol['selected']] for s in ['48','65'])
    files=[p/'fits.csv' for p in dirs if (p/'fits.csv').exists()]
    df=pd.concat([read_csv(p) for p in files],ignore_index=True)
    keys=['model','sigma_disc','heads']
    if partial:
        df=df[df.groupby(keys).case.transform('size')==45]
    else:
        assert len(df)==945 and df.file.nunique()==765
        assert not df.duplicated(keys+['case','seed']).any()
        assert df.groupby(keys+['seed']).case.nunique().eq(15).all()
        assert df.groupby(keys+['case']).seed.nunique().eq(3).all()
        assert df.groupby(keys).size().eq(45).all()
        assert df[df.heads==0].groupby(['case','seed']).k_rmse.std().max()<1e-7
    np.testing.assert_allclose(df.sigma_eff,np.hypot(.30,df.sigma_disc))
    np.testing.assert_allclose(df.coverage95,df.hits95/22500)
    assert (df.head_cov_disc>=df.head_cov_base).all()
    ref=df.loc[df.heads==0,['model','sigma_disc','case','seed','head_rmse']].rename(columns={'head_rmse':'h0'})
    df=df.merge(ref,on=['model','sigma_disc','case','seed'],validate='many_to_one')
    df['mse']=df.head_rmse**2
    df['mse0']=df.h0**2
    fields=['k_rmse','k_r2','k_sd','coverage95','qcoverage95','head_rmse','head_r2','head_cov_base','head_cov_disc','head_cov_obs','head_sd']
    per_seed=df.groupby(keys+['seed'])[fields+['mse','mse0']].mean()
    per_seed['head_mse_skill']=1-per_seed.pop('mse')/per_seed.pop('mse0')
    groups=per_seed.groupby(keys).mean()
    gs=per_seed.groupby(keys).std().add_suffix('_seed_sd')
    cases=df.groupby(keys+['case'])[fields].mean()
    gc=cases.groupby(keys).std().add_suffix('_case_sd')
    groups=groups.join(gs).join(gc).reset_index()
    groups['sigma_eff']=np.hypot(.3,groups.sigma_disc)
    contrasts=[]
    for (m,s),p in cases.reset_index().groupby(['model','sigma_disc']):
        ks=p.pivot(index='case',columns='heads',values='k_rmse')
        ds=ks[900]-ks[300]
        hs=p.pivot(index='case',columns='heads',values='head_rmse')
        k0=cases.loc[m,0.,900].k_rmse
        paired=ks[900]-k0
        contrasts.append(dict(model=m,sigma_disc=s,lnK_rebound_900_minus_300=ds.mean(),cases_where_900_worse_than_300=int((ds>0).sum()),
                         lnK_change_900_vs_no_disc=paired.mean(),cases_improved_900_vs_no_disc=int((paired<0).sum()),
                         head_change_900_vs_no_disc=(hs[900]-cases.loc[m,0.,900].head_rmse).mean(),
                         lnK_change_900_vs_zero=(ks[900]-ks[0]).mean()))
    old=read_csv(WORK/'exp_ac/block_a1_groups.csv')
    old=old[(old.method=='joint')&(old.scenario=='pooled')][['n_head_obs','k_rmse','head_rmse','coverage95','head_mse_skill']]
    if not partial:
        export(T2/'per_case.csv',cases.reset_index())
        export(T2/'by_seed.csv',per_seed.reset_index())
        export(T2/'groups.csv',groups)
        export(T2/'contrasts.csv',pd.DataFrame(contrasts))
    return dict(protocol=protocol,archived_A1=records(old),baseline_max_abs_differences=read(T1/'baseline_check.json'),
                groups=records(groups),contrasts=contrasts,n_rows=len(df),unique_fits=int(df.file.nunique()))

if __name__=='__main__':
    if (T1/'forward.json').is_file():
        trajectory()
    synthetic()
    physical(False)
    physical(True)
    print("Synthetic summaries regenerated under", BASE)
