from inversion import *
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF
AR=ARCH/'scripts'
bl=defs(AR/'run_formal_baselines.py','normalize_x_tensor surrogate_head batch_surrogate_heads gp_kriging ensemble_smoother',globals())
M4=D/'m4'
def main():
    net,st=start()
    # The old network is only for matching the provenance of the stored classical arrays.
    old=torch.load(DATA/'checkpoints/mf6_pilot_unet.pt',map_location='cpu',weights_only=True)
    audit=js(VP/'checkpoint_audit.json')
    assert audit['best_epoch']==96 and old['stats']==audit['checkpoint_stats']
    net96=pilot.UNetSmall(base=32).cuda();net96.load_state_dict(old['model']);net96.eval().requires_grad_(False)
    cfg=pilot.make_config('journal_identifiable_train')
    cfg.k_obs_count=231;cfg.head_obs_counts=(300,);cfg.svi_steps=500
    cfg.kl_rank=64;cfg.kl_n_inducing=900;cfg.residual_scale=.18;cfg.head_noise=.30;cfg.logk_noise=.20
    assert cfg.seed==SEED and cfg.kl_length_scale==12
    b=npz(FIG/f'basis_{SEED}_lc12.npz')
    basis,lam=[torch.from_numpy(b[k]) for k in ('basis','eigenvalues')]
    baseline=read(AR/'make_figure11_method_comparison_fields.py')
    assert 'ensemble_rng = np.random.default_rng(SEED + 100000 + case_id)' in baseline and 'residual_scale=0.35,' in baseline
    allrows=[]
    for i in REPS:
        f=inputs(i,True)
        x=np.concatenate([f['true'][None],f['x_other']])
        kp,hp=f['k_points'],f['head_points']
        archive=npz(AC/f'figure8_fields/case_{i:04d}_{str(f["scenario"])}_method_fields.npz')
        for k in ['true','head_true','k_points','head_points','idw']:np.testing.assert_array_equal(archive[k],f[k])
        def es(nn,stats):
            return bl.ensemble_smoother(nn,x,f['idw'],f['true'],f['head_true'],kp,hp,cfg,stats,basis,lam,
                DEVICE,np.random.default_rng(SEED+100000+i),64,residual_scale=.35,logk_noise=.20,head_noise=.30)
        es96,_=es(net96,old['stats'])
        es150,he=es(net,st)
        gp=bl.gp_kriging(kp,f['k_values'],f['true'].shape)
        pin=pilot.run_physics_map_inversion(x,f['true'],f['idw'],f['head_true'],hp,kp,cfg,basis,lam,DEVICE,seed=SEED+i*17,use_head=True)
        for name,kkey,hkey,recomputed in [('idw','idw','idw_head',f['idw']),('gp','gp_kriging','gp_head',gp),
                ('es','ensemble','ensemble_head',es96),('pinn','pinn_map','pinn_head',pin['logk_mean'])]:
            prior_k=archive[kkey]
            prior_h=archive[hkey]
            k=es150 if name=='es' else prior_k
            h150=bl.surrogate_head(net,x,k,st,DEVICE)
            h150_archive=bl.surrogate_head(net,x,prior_k,st,DEVICE)
            native=prior_h if name=='pinn' else h150
            if name=='es':np.testing.assert_allclose(h150,he,atol=1e-6)
            legacy_check=pin['head_mean'] if name=='pinn' else bl.surrogate_head(net96,x,prior_k,old['stats'],DEVICE)
            delta_k=float(abs(recomputed-prior_k).max())
            delta_h=float(abs(legacy_check-prior_h).max())
            note('archive check',name,i,delta_k,delta_h)
            assert metrics(prior_k,recomputed)[0] < (.03 if name=='pinn' else .002)
            assert metrics(prior_h,legacy_check)[0] < (.03 if name=='pinn' else .002)
            p=M4/f'{name}_{i}.npz'
            save(p,case_id=i,k_points=kp,head_points=hp,logk_mean=k,head_mean=native,forward150_head=h150,
                 logk_error=k-f['true'],head_error=native-f['head_true'],forward150_error=h150-f['head_true'],
                 truth_logk=f['true'],truth_head=f['head_true'])
            if name=='es':save(M4/f'archive_check/es96_{i}.npz',logk_mean=prior_k,head_mean=prior_h,forward150_head=h150_archive)
            r=dict(case=i,method=name,fields=source(p),learned_prior_used=False,unet_in_lnK_update=name=='es',
                archived_head_source='PINN-MAP' if name=='pinn' else 'epoch96',head_source='PINN-MAP' if name=='pinn' else 'forward150',
                lnK_source='recomputed_forward150' if name=='es' else 'verified_archive',max_legacy_lnK_delta=delta_k,max_legacy_head_delta=delta_h,
                legacy_k_rmse=metrics(f['true'],prior_k)[0],legacy_head_rmse=metrics(f['head_true'],prior_h)[0],
                forward150_on_archived_k_rmse=metrics(f['head_true'],h150_archive)[0],forward150_head_rmse=metrics(f['head_true'],h150)[0],
                forward150_head_r2=metrics(f['head_true'],h150)[1],**grid_metrics(f,dict(logk_mean=k,head_mean=native)))
            allrows.append(r)
        table(M4/'classical.csv',allrows)
    write(M4/'classical.json',allrows)
if __name__=='__main__':main()
