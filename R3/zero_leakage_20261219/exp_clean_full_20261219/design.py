from base import *
from itertools import product
NK_SRC=W/'exp_nk/run_nk_density_sensitivity.py'
C_SRC=AC/'run_block_c_modern_baselines.py'
A_SRC=AC/'run_block_a_coverage_and_sensitivity.py'
V_SRC=VP/'run_vidgp_and_picd_benchmarks.py'
COMMON='common_idw'
SCENARIOS=('smooth','mixed','stripe')
IDS=tuple(TEST)
OBS_SEED=20260926
NK=(40,100,231);RHOS=(.18,1.);HEADS=(0,300)
DENSITIES=(0,10,25,50,100,200,300,500,900)
STEPS,DRAWS,RANK,CELLS=500,200,64,22500
N_FITS=540
METRICS=('k_rmse','k_r2','head_rmse','head_r2','k_sd','coverage95_pct','qcoverage95_pct')
IMPROVEMENTS=('k_rmse_reduction_pct','head_rmse_reduction_pct','head_mse_skill')
BOTH=tuple(f'{metric}_{nh}' for metric in METRICS for nh in HEADS)
GRID=next(ast.literal_eval(n.value) for n in ast.parse(read(A_SRC)).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='GRID')
assert len(set(tuple(x[1:]) for x in GRID))==len(GRID)==10
NR=defs(NK_SRC,'scores field_scores check_draws labels avg sd condition improvements seed_summary aggregate',globals())
DRAW_IDS=np.sort(np.random.default_rng(SEED+576).choice(200,64,replace=False))
assert DRAW_IDS.tolist()==js(W/'exp_rerun_tests/test2_discrepancy_likelihood/protocol.json')['mf6_draw_indices']
def original(i,nh,seed,mode='base'):
    return OLD/f'fits/idw_150_svi_{mode}_{nh}_{i}_{seed}.npz'
def original_t2(i,method,mode='base'):
    pre='extra' if method in ['vidgp','kldnn','picd'] else 'table2'
    return OLD/f'fits/{pre}_150_{method}_{mode}_300_{i}_{SEEDS[0]}.npz'
def source(p):return Path(os.path.relpath(p,D)).as_posix()
def grid_metrics(f,v):
    kr,k2=metrics(f['true'],v['logk_mean']);hr,h2=metrics(f['head_true'],v['head_mean'])
    d=dict(k_rmse=kr,k_r2=k2,head_rmse=hr,head_r2=h2)
    if 'logk_sd' in v:
        z=NR.scores(f,v)
        for k in d:assert abs(z[k]-d[k])<1e-11
        sd=v['head_sd'].astype(float)
        err=np.abs(v['head_mean'].astype(float)-f['head_true'])
        d.update(**z,head_sd=sd.mean(),head_cov=np.mean(err<=1.96*sd),head_val_disc_cov=np.mean(err<=1.96*np.hypot(sd,DISC)))
    return d
def check_metrics(results,ref,keys=None,atol=2e-12):
    diff={}
    for k in keys or results.keys()&ref.keys():
        if ref[k] not in ('',None):
            diff[k]=abs(float(results[k])-float(ref[k]))
            assert diff[k]<atol,(k,results[k],ref[k],diff[k])
    assert diff
    return max(diff.values())
def verify():
    import run_mf6_pilot_experiments as pilot
    cfg=pilot.Config(**js(DATA/'config.json'))
    with np.load(DATA/'data/mf6_pilot_dataset.npz') as a:
        assert np.flatnonzero(a['split']=='train').tolist()==TRAIN and np.flatnonzero(a['split']=='eval').tolist()==TEST
        data={k:a[k] for k in ['x','logk','head','scenario','case_id']}
    np.testing.assert_array_equal(data['x'][:,0],data['logk'])
    np.testing.assert_array_equal(data['case_id'],np.arange(165))
    stats=defs(OLD/'train.py','stats arr',dict(globals(),F=FZ['F'])).stats
    for kind in ('forward','prior'):
        for name,ids in [('selected',FZ['F']),('refit',TRAIN)]:
            assert stats(data,ids)==FZ[kind][name]['stats']
        hist=rows(OLD/(kind+'120.csv'))
        fw=kind=='forward'
        best=min(hist[100:] if fw else hist,key=lambda r:float(r['composite' if fw else 'rmse']))
        assert int(best['epoch'])==FZ[kind]['selected']['epoch']==len(rows(OLD/(kind+'150.csv')))
        if fw:assert float(best['rmse'])==DISC
    mu=float(data['logk'][TRAIN].mean(dtype='d'))
    assert abs(mu-js(AC/'block_a_protocol.json')['train_mean'])<1e-12 and round(mu,8)==.35413646
    selection,tr=js(KL/'selection.json'),js(KL/'training.json')
    assert selection['fit_ids']==FZ['F'] and selection['validation_ids']==FZ['V'] and tr['train_ids']==TRAIN
    best=min(selection['trials'],key=lambda r:r['validation_rmse_m'])
    assert tr['fit']['config']==best['config'] and selection['selected_epoch']==tr['fit']['epochs']==best['best_epoch']
    vae,vt=js(VP/'vae_fit.json')['config'],js(VP/'vae_tuning.json')
    assert vae['train_ids']==TRAIN and vae['mean']==mu and vae['std']==float(data['logk'][TRAIN].std(dtype='d'))
    assert vae['beta']==vt['selected']['beta']==.08 and vae['augment'] and vae['epochs']==300
    val=[i-j for i in REPS for j in range(5,0,-1)]
    for item in vt['pilots']:assert item['config']['train_ids']==[i for i in TRAIN if i not in val]
    picd=js(VP/'picd_tuning.json')
    assert all(r['case_id']==104 for r in picd['pilots']) and js(VP/'vi_tuning.json')['case_id']==104 and 104 in TRAIN
    viable=[r for r in picd['pilots'] if r['pde_drop']>=100 and r['decoder_to_mf6']<=.03]
    assert min(viable,key=lambda r:r['mf6_rmse'])==picd['selected']
    extra=dict(pilot=pilot,ARCHIVED=A,INPUTS=W/'exp_nk/nk_inputs')
    arch=defs(NK_SRC,'archived_case arrays input_path',dict(globals(),**extra))
    g=np.random.default_rng(SEED+919)
    base=npz(A/'basis_20260926_lc12.npz')
    for key in ['basis','eigenvalues']:
        for where in [AC/'block_c_inputs/common_idw',W/'exp_nk/nk_inputs']:
            np.testing.assert_array_equal(base[key],npz(where/'basis_20260926_lc12.npz')[key])
    src=js(OLD/'summary.json')['block1']['inversions']
    xref={r['code']:r for r in rows(OLD/'synthetic_all_fits.csv')}
    refs=[];delta=[]
    for i in TEST:
        a=inputs(i)
        nk=arch.archived_case(i,cfg,data)
        fixed=npz(W/f'exp_nk/nk_inputs/input_{i:04d}.npz')
        for k in nk:np.testing.assert_array_equal(nk[k],fixed[k])
        b=npz(AC/f'block_c_inputs/common_idw/input_{i:04d}.npz')
        for k in ['true','head_true','x_other','k_points','head_points','k_values','head_values','idw']:
            np.testing.assert_array_equal(a[k],b[k])
        kp,hp=pilot.choose_obs(cfg,g,231),pilot.choose_obs(cfg,g,300)
        if i in REPS:
            f=inputs(i,True)
            for k in ['true','head_true','x_other']:np.testing.assert_array_equal(a[k],f[k])
            for k,p in [('k',kp),('head',hp)]:
                np.testing.assert_array_equal(f[k+'_points'],p)
                np.testing.assert_array_equal(f[k+'_values'],f['true' if k=='k' else 'head_true'][tuple(p.T)])
            np.testing.assert_array_equal(f['idw'],pilot.idw_interpolate(kp,f['k_values'],cfg))
            for method in ['joint_svi','es_mda','randomized_map','vidgp','picd','kldnn']:
                p=original_t2(i,method)
                v=npz(p);finite(v)
                assert float(v['sigma'])==.3 and int(v['case_id'])==i
                r=grid_metrics(f,v)
                delta.append(check_metrics(r,xref[p.stem]))
                refs.append(dict(code=p.stem,case=i,mode='base',method=method,heads=300,seed=SEEDS[0],fields=source(p),**r))
        for mode,nh,seed in product(['base','eff'],[0,300,900],SEEDS):
            p=original(i,nh,seed,mode)
            v=npz(p);finite(v)
            assert float(v['sigma'])==(.3 if mode=='base' else EFF) and int(v['case_id'])==i and int(v['fit_seed'])==seed+37*i+nh
            if mode=='eff' and not nh:
                prev=npz(original(i,0,seed))
                for k in ('z','logk_mean','head_mean'):np.testing.assert_array_equal(v[k],prev[k])
            NR.check_draws(v,a['idw'],.18,base['basis'],base['eigenvalues'])
            r=grid_metrics(a,v); delta.append(check_metrics(r,xref[p.stem]))
            refs.append(dict(code=p.stem,case=i,mode=mode,method='idw',heads=nh,seed=seed,fields=source(p),**r))
        note(i,len(refs),max(delta))
    for ref in src['idw']+src['table2']:
        if ref.get('n_train',150)!=150 or ('method' in ref and ref['mode']!='base'):continue
        subset=[r for r in refs if r['method']==ref.get('method','idw') and r['mode']==ref['mode'] and r['heads']==ref.get('heads',300)]
        assert len(subset)==(45 if 'method' not in ref else 3)
        m={k:np.mean([r[k] for r in subset]) for k in grid_metrics(a,v) if k in subset[0]}
        delta.append(check_metrics(m,ref))
    assert len(refs)==288
    table('checks/frozen_fits.csv',refs)
    write('checks/design.json',dict(train_ids=TRAIN,heldout=TEST,selected_fit=FZ['F'],validation=FZ['V'],overlap=0,
        stats_recomputed=True,forward_epoch=144,prior_epoch=13,forward_refit=150,prior_refit=150,sigma_disc=DISC,sigma_eff=EFF,
        common_obs_seed=OBS_SEED,table2_obs_seed=SEED+919,common_cases=15,nested_nk_verified=True,table2_cases=3,
        idw_checked=270,table2_checked=18,max_abs_metric_delta=max(delta),training_constant=mu,grid=GRID,draw_ids=DRAW_IDS,
        vae_train_ids=vae['train_ids'],vae_tune_val=val,vae_beta=vae['beta'],vae_augment=vae['augment'],vae_epochs=vae['epochs'],
        picd_pilot=104,picd_filters=picd['selected']['filters'],picd_weight=picd['selected']['weight'],
        kldnn_config=best['config'],kldnn_epochs=best['best_epoch'],kldnn_train_ids=tr['train_ids'],kldnn_validation_ids=selection['validation_ids']))
if __name__=='__main__':verify()
