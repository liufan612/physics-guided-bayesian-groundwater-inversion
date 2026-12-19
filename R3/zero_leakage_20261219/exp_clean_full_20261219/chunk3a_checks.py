"""Common-layout inputs, frozen populations, PICD and KL-DNN archive evidence."""
from tables import *
import torch
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
torch.set_num_threads(1)
import run_mf6_pilot_experiments as pilot
sys.path.insert(0,str(KL))
from network import fit_projections

def check():
    layout=js('checks/design.json')
    assert layout['train_ids']==TRAIN and layout['heldout']==TEST and not set(TRAIN)&set(TEST)
    cfg=pilot.Config(**js(DATA/'config.json'))
    with np.load(DATA/'data/mf6_pilot_dataset.npz') as data:
        assert np.where(data['split']=='train')[0].tolist()==TRAIN and np.where(data['split']=='eval')[0].tolist()==TEST
        X,H,K=(data[key] for key in ['x','head','logk'])
    assert np.array_equal(X[:,0],K)
    mu=K[TRAIN].mean(dtype='d')
    assert mu==layout['training_constant'] and round(mu,8)==.35413646
    ck=torch.load(OLD/'forward150.pt',map_location='cpu',weights_only=True)
    assert ck['fit_ids']==TRAIN and ck['epoch']==144 and ck['validation_ids']==[]
    assert FZ['forward']['selected']['fit_ids']==FZ['F'] and FZ['forward']['selected']['validation_ids']==FZ['V']
    assert sorted(FZ['F']+FZ['V'])==TRAIN
    stats=defs(OLD/'train.py','stats arr',dict(globals(),F=FZ['F'])).stats
    assert stats({'x':X,'head':H,'logk':K},TRAIN)==ck['stats']
    vae=torch.load(VP/'convvae.pt',map_location='cpu',weights_only=True)['config']
    assert vae['train_ids']==TRAIN and vae['mean']==mu and vae['std']==K[TRAIN].std(dtype='d') and vae['epochs']==300
    vt=js(VP/'vae_tuning.json')
    val=layout['vae_tune_val']
    assert len(val)==15 and set(val)<=set(TRAIN)
    for pilot_ in vt['pilots']:assert pilot_['config']['train_ids']==[k for k in TRAIN if k not in val]
    assert vt['selected']['beta']==vae['beta']==.08
    selection=js(KL/'selection.json')
    assert selection['fit_ids']==FZ['F'] and selection['validation_ids']==FZ['V']
    best=min(selection['trials'],key=lambda x:x['validation_rmse_m'])
    kd=torch.load(KL/'kldnn.pt',map_location='cpu',weights_only=True)
    assert kd['ids']==TRAIN and kd['record']['config']==best['config'] and kd['record']['epochs']==best['best_epoch']
    # Rebuild the entire empirical projection from just the training rows.
    projectors,info=fit_projections(torch.from_numpy(X[TRAIN]),torch.from_numpy(H[TRAIN]),best['config']['smooth'])
    err={}
    for key,new in projectors.items():
        ref=kd['projectors'][key]
        # Individual principal components may differ by a sign between BLAS builds.
        if key in ('kproj','hdecode','hproj','kshift'):
            new,ref=new.abs(),ref.abs()
        diff=float((new-ref).abs().max())
        err[key]=diff
        torch.testing.assert_close(new,ref,atol=1.e-5,rtol=1.e-5)
    pt=js(VP/'picd_tuning.json')
    assert {r['case_id'] for r in pt['pilots']}=={104} and 104 in TRAIN
    viable=[r for r in pt['pilots'] if r['pde_drop']>=100 and r['decoder_to_mf6']<=.03]
    assert min(viable,key=lambda x:x['mf6_rmse'])==pt['selected']
    # Validate the per-case adapter and that the fitted PICD decoder is reset from scratch.
    picd=read(V_SRC)
    src=picd[picd.index('class CoupledFit'):picd.index('def picd_stats')]
    assert 'load_state_dict(HeadDecoder(self.filters).state_dict())' in src and 'self.z.zero_()' in src
    assert 'surrogate(' not in src and 'ins["idw"]' in src and 'kmis' in src and 'hmis' in src
    data=index(js('checks/baselines.json'),'method','case')
    out=[]
    for pos,i in enumerate(TEST):
        f=inputs(i)
        common=npz(AC/f'block_c_inputs/common_idw/input_{i:04d}.npz')
        rng=np.random.default_rng(OBS_SEED+1009*pos)
        kp,hp=pilot.choose_obs(cfg,rng,231),pilot.choose_obs(cfg,rng,900)
        kv,hv=K[i][tuple(kp.T)],H[i][tuple(hp.T)]
        idw=pilot.idw_interpolate(kp,kv,cfg)
        for key,expected in [('k_points',kp),('head_points',hp),('k_values',kv),('head_values',hv),('x_other',X[i,1:]),('idw',idw)]:
            np.testing.assert_array_equal(f[key],expected)
            np.testing.assert_array_equal(common[key],expected)
        for method in ['kldnn','picd']:
            r=data[method,i]
            assert 'common_idw' in r['fields'] and r['max_metric_delta']<2e-10
            v=npz(r['fields'])
            mf=physical_index('frozen')[r['fields']]
            assert mf['normal_termination'] and mf['case']==i
            replay=npz(mf['physical'])
            np.testing.assert_array_equal(v['mf6_head'],replay['mf6_head'])
            np.testing.assert_array_equal(v['logk_mean'],replay['logk_mean'])
            if method=='kldnn':
                for name,x in [('prior_mean',idw),('k_points',kp),('head_points',hp[:300]),('k_values',kv),('head_values',hv[:300])]:
                    np.testing.assert_array_equal(v[name],x)
                assert r['decreased']==40 and r['min_initial_head_gradient_norm']>0
            else:
                assert r['picd_pde_error']<1.e-12
                dk=.5*np.sum(((v['logk_mean'][tuple(kp.T)].astype(float)-kv)/.2)**2)
                dh=.5*np.sum(((v['head_mean'][tuple(hp[:300].T)]-hv[:300])/.3)**2)
                np.testing.assert_allclose([dk,dh],v['terms'][1:3],rtol=2.e-6,atol=1.e-7)
            out.append(dict(case=i,method=method,layout='common_idw',n_k=231,n_head=300,prior='IDW',sigma_k=.20,sigma_h=.3,
                        case_in_training=False,case_in_selection=False,common_layout_verified=True,forward_unet_used=False,
                        learned_prior_used=False,fit_seed=r['fit_seed'],fields=r['fields'],metrics_max_delta=r['max_metric_delta'],
                        mf6_replay_exact=True,physical=mf['physical']))
    assert len(out)==30
    table('checks/chunk3a_common_layout.csv',out)
    write('checks/chunk3a_leakage.json',dict(train=TRAIN,test=TEST,overlap=[],fit120=FZ['F'],val30=FZ['V'],
          recomputed_forward_stats=True,epoch=144,training_mean=mu,vae_train_ids=vae['train_ids'],vae_validation_ids=val,
          vae_epochs=vae['epochs'],kldnn_train_ids=kd['ids'],kldnn_epochs=kd['record']['epochs'],kl_projection_abs_max_deltas=err,
          picd_selection_case=104,picd_parameters_reset=True,picd_uses_forward_unet=False,kl_uses_forward_unet=False,common_records=out))
    note(len(out),'common rows, no overlap; max KL projector discrepancy',max(err.values()))
if __name__=='__main__':check()
