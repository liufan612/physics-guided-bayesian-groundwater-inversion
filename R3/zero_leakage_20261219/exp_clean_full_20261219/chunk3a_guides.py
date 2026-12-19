from tables import *
def generate():
    records=js('m1/guide_fits.json')
    assert len(records)==216
    finals=[]
    for r in records:
        if r['step']!=1500:continue
        p=r['fields'];v=npz(p);finite(v)
        stats=js(Path(p).with_suffix('.json'))
        assert stats[-1]==r and [x['step'] for x in stats]==[500,1000,1500]
        assert v['z'].shape==(256,64) and len(v['losses'])==1500
        cov=v['covariance']
        np.linalg.cholesky(cov)
        if r['guide']=='diagonal':assert not np.any(cov-np.diag(cov.diagonal()))
        f=inputs(r['case'],r['layout']=='table2')
        np.testing.assert_allclose(v['logk_error'],v['logk_mean']-f['true'],atol=1e-6)
        np.testing.assert_allclose(v['head_error'],v['head_mean']-f['head_true'],atol=1e-6)
        ph=physical_data(p,'benchmark')
        np.testing.assert_array_equal(npz(ph['physical'])['logk_mean'],v['logk_mean'])
        assert abs(metrics(f['true'],v['logk_mean'])[0]-r['logk_rmse'])<2e-6
        assert abs(metrics(f['head_true'],v['head_mean'])[0]-r['head_rmse_m'])<2e-6
        finals.append(dict(**r,**ph))
    groups=[('common','idw',0),('common','idw',300),('table2','idw',300),('table2','learned',300)]
    order=['layout','prior','heads','guide']
    idx=index(finals,*order,'case','seed')
    finals=[idx[(*setting,guide,i,seed)] for setting,guide,i,seed in product(groups,['diagonal','fullrank'],REPS,[11,22,33])]
    assert len(idx)==len(finals)==72
    keys='logk_rmse logk_r2 sd_mean width95_mean coverage95_fraction spread_error_r latent_cov_trace latent_abs_corr_offdiag_mean latent_abs_corr_offdiag_max head_rmse_m head_r2 head_sd head_qcoverage head_gcoverage mf6_rmse mf6_r2 cov_relative_error mean_rmse_to_exact'.split()
    old={r['fields'] for r in js('tables/guide_fits_completed.json')}
    assert len(old)==30 and old<={r['fields'] for r in finals}
    assert len(index(records,'fields','step'))==216
    table('m1/guide_fits.csv',records)
    publish('FigS8_all',finals)
    publish('FigS8_by_case',summarize(finals,order+['case'],keys,True))
    av=summarize(finals,order,keys,True)
    assert len(av)==8 and all(x['n']==9 for x in av)
    for x in av:x.update(seeds='11,22,33',cases='50,105,160',steps=1500,head_draws=256)
    publish('FigS8_guides',av)
    note('72 verified, 24 cases x guide, 8 summaries')
if __name__=='__main__':generate()
