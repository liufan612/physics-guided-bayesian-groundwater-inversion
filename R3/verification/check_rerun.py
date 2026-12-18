"""Independent numerical checks. Read saved fit arrays, physical draws, and solver outputs, no fitting."""
from aggregate import *
def check_score():
    proto=read(T2/'protocol.json')
    valid=proto['ids']
    n=0
    worst=0.
    for dir0 in [T1,T2]:
        for fn in sorted(dir0.glob('*_d??/fits.csv')):
            df=read_csv(fn)
            for cid,part in df.groupby('case'):
                truth=WORK/f'exp_ac/block_a_inputs/input_{cid:04d}.npz'
                with np.load(truth) as d:
                    k,h=d['true'].astype(float),d['head_true'].astype(float)
                for r in part.itertuples():
                    with np.load(BASE/r.file) as zd:
                        assert int(zd['fit_seed'])==r.seed+37*cid+r.heads
                        assert float(zd['disc'])==(0 if r.heads==0 else r.sigma_disc)
                        assert zd['z'].shape==(200,64)
                        ke=k-zd['logk_mean']
                        he=h-zd['head_mean']
                        hs=zd['head_sd'].astype(float)
                        diff=[np.sqrt(np.mean(ke*ke))-r.k_rmse,np.sqrt(np.mean(he*he))-r.head_rmse,
                            (np.abs(ke)<=zd['logk_sd'].astype(float)*1.96).mean()-r.coverage95,
                            ((k>=zd['q025'])&(k<=zd['q975'])).mean()-r.qcoverage95,
                            (he**2<=1.96**2*hs**2).mean()-r.head_cov_base,
                            (he**2<=1.96**2*(hs**2+r.sigma_disc**2)).mean()-r.head_cov_disc]
                        worst=max(worst,max(np.abs(diff)))
                        n+=1
    assert worst<1e-10 and n==945,(n,worst)
    return dict(rows=n,max_abs_metric_error=worst)
def check_replay():
    worst=0.
    n=0
    draws=read(T2/'protocol.json')['mf6_draw_indices']
    for root in [T1,T2]:
        df=read_csv(root/'mf6/fits.csv')
        for r in df.itertuples():
            cid=r.case
            tag=f'{r.model}_{cid}_{r.heads}_{r.seed}.npz'
            src=WORK/f'exp_ac/block_a_inputs/input_{cid:04d}.npz'
            parent=root/(r.model+'_d00' if root==T1 else r.model)
            with np.load(root/'replay_inputs'/tag) as x,np.load(root/'mf6'/tag) as y,np.load(src) as raw,np.load(parent/f'{cid}_{r.heads}_{r.seed}.npz') as z:
                np.testing.assert_array_equal(x['ids'],draws)
                np.testing.assert_array_equal(y['ids'],draws)
                np.testing.assert_array_equal(x['lnK_mean'],z['logk_mean'])
                h=y['heads'].astype(float)
                pred=x['heads'].astype(float)
                truth=raw['head_true'].astype(float)
                assert len(h)==len(pred)==64 and np.isfinite(h).all()
                diff=[np.sqrt(np.square(pred-h).mean(axis=(1,2))).mean()-r.disc_rmse,
                      np.sqrt(((h.mean(0)-truth)**2).mean())-r.mf6_rmse,
                      np.sqrt(((pred.mean(0)-truth)**2).mean())-r.surrogate_rmse,
                      np.sqrt(((raw['true'].astype(float)-x['lnK_mean'])**2).mean())-r.k_rmse]
                lo,hi=np.percentile(h,[2.5,97.5],axis=0)
                diff.append(((lo<=truth)&(truth<=hi)).mean()-r.mf6_q95)
                worst=max(worst,max(abs(np.array(diff))))
                n+=len(h)
    assert n==9792 and worst<1e-10
    return dict(paired_draws=n,max_abs_metric_error=worst)

if __name__ == '__main__':
    print(check_score())
    print(check_replay())
