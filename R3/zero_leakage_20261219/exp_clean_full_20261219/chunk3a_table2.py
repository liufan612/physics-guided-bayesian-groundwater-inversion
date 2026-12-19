"""One row per named method, with the historical nine also available separately."""
from tables import *
import torch
import run_mf6_pilot_experiments as pilot
match_gpu='--match-gpu' in sys.argv
if not match_gpu:assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
torch.set_num_threads(1)
NAMES={'idw':'IDW','gp':'GP kriging','es':'1-pass ES','pinn':'PINN-MAP','es_mda':'ES-MDA','randomized_map':'Randomized MAP','vidgp':'VI-DGP','kldnn':'KL-DNN','picd':'PICD','joint_svi':'Joint SVI'}
@torch.inference_mode()
def compile_table():
    ck=torch.load(OLD/'forward150.pt',map_location='cpu',weights_only=True)
    assert ck['epoch']==144 and ck['fit_ids']==TRAIN and ck['stats']==FZ['forward']['refit']['stats']
    net=pilot.UNetSmall(base=32)
    net.load_state_dict(ck['model'])
    net.eval().requires_grad_(False)
    st=ck['stats']
    if match_gpu:
        while not (D/'checks/chunk3a_modern.json').is_file():time.sleep(.25)
        assert js('checks/chunk3a_modern.json')['status']=='ok'
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        netcuda,stats=network()
        assert stats==st
    code=ARCH/'scripts/run_formal_baselines.py'
    head=defs(code,'normalize_x_tensor surrogate_head',globals()).surrogate_head
    data=js(T/'Table2_by_case.json')
    audit=js(T/'Table2_classical_dependency.json')
    assert len(audit)==12 and not any(r['learned_prior_used'] for r in audit)
    assert {r['method'] for r in audit if r['unet_in_lnK_update']}=={'es'}
    oldorder=[]
    for r in rows(C/'c2_modern_baselines/table2.csv'):
        if r['version']=='C' and int(r['case_id'])==50:oldorder.append('joint_svi' if r['method_id']=='learned' else r['method_id'])
    assert len(oldorder)==9 and set(NAMES)-set(oldorder)=={'kldnn'}
    bycase=index(data,'case','method')
    cases=[];checks=[]
    for i in REPS:
        f=inputs(i,True)
        fields={}
        for name in NAMES:
            r=bycase[i,name]
            v=npz(r['fields'])
            k=v['logk_mean']
            x=np.concatenate([k[None],f['x_other']])
            hcpu=head(net,x,k,st,torch.device('cpu'))
            h=head(netcuda,x,k,st,torch.device('cuda:0')) if match_gpu else v.get('forward150_head',hcpu)
            fields[name+'_forward150_head']=h
            fields[name+'_forward150_error']=h-f['head_true']
            q=npz(r['physical'])
            np.testing.assert_array_equal(k,q['logk_mean'])
            assert abs(metrics(f['head_true'],q['mf6_head'])[0]-r['mf6_rmse'])<1.e-12
            rmse,r2=metrics(f['head_true'],h)
            if 'forward150_head' in v:
                assert abs(rmse-r['forward150_head_rmse'])<1.e-5
                if match_gpu:
                    np.testing.assert_allclose(h,v['forward150_head'],atol=2.e-5)
                    h=v['forward150_head']
                    rmse,r2=metrics(f['head_true'],h)
            if match_gpu or 'forward150_head' in v:
                checks.append(dict(case=i,method=name,cpu_gpu_field_rmse=metrics(h,hcpu)[0],cpu_gpu_rmse_delta=abs(rmse-metrics(f['head_true'],hcpu)[0])))
            r.update(method_name=NAMES[name],prior={'idw':'none','gp':'none','pinn':'IDW','es':'IDW','picd':'IDW','vidgp':'Conv-VAE'}.get(name,'prior150'),
                     forward150_head_rmse=rmse,forward150_head_r2=r2,
                     forward150_device='CUDA' if match_gpu or 'forward150_head' in v else 'CPU',
                     forward150_to_mf6_rmse=metrics(h,q['mf6_head'])[0],
                     historical_nine=name in oldorder,
                     unet_in_lnK_update=name in ['es','joint_svi','es_mda','randomized_map','vidgp'],
                     learned_unet_prior=name in ['joint_svi','es_mda','randomized_map','kldnn'],
                     forward150_fields=f'maps/Table2_Fig3_5_8/case_{i}_forward150.npz')
            if name=='randomized_map':
                assert len(v['z'])==40 and (v['cost_final']<v['cost_initial']).all() and float(v['sigma'])==.3
                alt=npz(original_t2(i,'kldnn'))
                for k in ['z0','ystar']:np.testing.assert_array_equal(v[k],alt[k])
            cases.append(r)
        save(D/f'maps/Table2_Fig3_5_8/case_{i}_forward150.npz',**fields)
    publish('Table2_complete_by_case',cases)
    write('checks/chunk3a_forward150_devices.json',checks)
    keys='method method_name head_source prior draws historical_nine unet_in_lnK_update learned_unet_prior forward150_device'.split()
    aggregate=summarize(cases,keys,SCORES+['forward150_head_rmse','forward150_head_r2','forward150_to_mf6_rmse'],True)
    assert len(aggregate)==10 and all(r['n']==3 for r in aggregate)
    for x in aggregate:
        x.update(cases='50,105,160',n_k_obs=231,n_head_layout=300)
        for k in ['coverage95','qcoverage95','head_cov']:
            if k in x:x[k+'_pct']=100*x[k]
    out={x['method']:x for x in aggregate}
    publish('Table2_complete',aggregate)
    publish('Table2_full_rerun_c_9',[out[k] for k in oldorder])
    publish('Table2_9_baselines',[x for x in aggregate if x['method']!='joint_svi'])
    if match_gpu:
        write('checks/chunk3a_table2_gpu.json',dict(all_cuda=True,n=len(cases),check_count=len(checks),max_device_rmse_delta=max(x['cpu_gpu_rmse_delta'] for x in checks)))
    note('Table 2',len(aggregate),'CPU to GPU max RMSE delta',max(c['cpu_gpu_rmse_delta'] for c in checks))
    for x in aggregate:print(x['method'],*[f'{x[k]:.5f}' for k in ['k_rmse','k_r2','head_rmse','forward150_head_rmse','mf6_rmse']])
if __name__=='__main__':compile_table()
