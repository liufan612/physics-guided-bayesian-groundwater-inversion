"""Matched forward replay. Run with CUDA disabled, confined to six E cores.
Compute the Case 160 NUTS head batches as the sampled chains become available.
"""
import os,ctypes
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
proc=ctypes.c_void_p(-1)
kernel=ctypes.windll.kernel32
assert kernel.SetPriorityClass(proc,0x4000) and kernel.SetProcessAffinityMask(proc,0x3f00)
from replay import *
import m1,run_mf6_pilot_experiments as pilot
from physical import launch
m1.DEV=torch.device('cpu')
torch.set_num_threads(6)

def forward():
    obj=torch.load(OLD/'forward150.pt',weights_only=True,map_location='cpu')
    assert obj['epoch']==FZ['forward']['selected']['epoch']==144
    assert obj['fit_ids']==TRAIN and not obj['validation_ids'] and obj['stats']==FZ['forward']['refit']['stats']
    assert FZ['forward']['selected']['fit_ids']==FZ['F'] and FZ['forward']['selected']['validation_ids']==FZ['V']
    assert obj['factor']==1
    net=pilot.UNetSmall(base=32)
    net.load_state_dict(obj['model'])
    return net.eval().requires_grad_(False).to(memory_format=torch.channels_last),obj['stats']

@torch.inference_mode()
def collect(t,z,heads,idx):
    start=time.perf_counter()
    cursor=0
    def hook(_,a,y):
        nonlocal cursor
        raw=y[:,0]*t.head_std+t.head_mean
        heads[idx[cursor:cursor+len(raw)]]=raw.flatten(1)
        cursor+=len(raw)
    handle=t.surrogate.register_forward_hook(hook)
    try: mean,count=t.predict_heads(z,batch_size=4)
    finally:handle.remove()
    elapsed=time.perf_counter()-start
    assert cursor==count==len(idx)
    actual=torch.zeros(22500,dtype=torch.float64)
    for j in range(0,count,64):actual+=heads[idx[j:j+64]].sum(0,dtype=torch.float64)
    np.testing.assert_allclose((actual/count).numpy().reshape(150,150),mean,atol=1e-4)
    note('forward150 CPU',count,round(elapsed,3))
    return elapsed

@torch.inference_mode()
def summarize_draws(t,z,heads,seconds):
    start=time.perf_counter()
    coeff=torch.from_numpy(z)*t.coefficient_scale
    k0=t.prior_mean.flatten()
    basis=t.basis.flatten(1)
    km=bb.draw_maps(5000,lambda sl:k0[sl]+coeff@basis[:,sl],t.device)
    hm=bb.draw_maps(5000,lambda sl:heads[:,sl],t.device)
    elapsed=seconds+time.perf_counter()-start
    y=t.head_true.double().flatten()
    cdf=torch.cat([torch.special.ndtr((y[j:j+512]-heads[:,j:j+512].double())/DISC).mean(0) for j in range(0,22500,512)]).cpu().numpy().reshape(150,150)
    return km,hm,cdf,dict(draws=5000,forward_s=seconds,summary_s=elapsed,summary_with_cdf_s=seconds+time.perf_counter()-start,forward_device='cpu',batch_size=4)

def replay_case(i,net,st):
    t,f=target(i,net,st)
    folder=M1/str(i)
    rng=np.random.default_rng(SEED+9117)
    for key,n in [('SVI',5000),('NUTS',8000)]:
        idx=rng.choice(n,5000,replace=False)
        ref=B/f'benchmark/{str(f["scenario"])}_{i}/replay/{key}_maps.npz'
        if ref.exists():
            with np.load(ref) as fix:np.testing.assert_array_equal(idx,fix['draw_indices'])
        out=folder/(key+'_maps.npz')
        meta=folder/(key+'_cpu.json')
        if meta.exists() and out.exists():continue
        note('start',i,key)
        heads=torch.empty(5000,22500)
        if key=='SVI':
            m1._read_svi(folder)
            z=npz(folder/'posterior_samples_svi.npz')['z'][idx]
            secs=collect(t,z,heads,np.arange(5000))
        else:
            z=np.empty((5000,64),np.float32)
            secs=0.
            for j in range(4):
                path=folder/f'chain_metrics/chain_{j+1:02d}.json'
                while not path.exists():time.sleep(.5)
                chain,_=m1._read_chain(folder,j)
                pos=np.flatnonzero(idx//2000==j)
                z[pos]=chain[idx[pos]%2000]
                secs+=collect(t,z[pos],heads,pos)
            while not (folder/'mcmc_metrics.json').exists():time.sleep(.5)
            np.testing.assert_array_equal(z,npz(folder/'posterior_samples_mcmc.npz')['z'].reshape(-1,64)[idx])
        km,hm,cdf,timing=summarize_draws(t,z,heads,secs)
        del heads
        v=dict(truth_logk=f['true'],truth_head=f['head_true'],prior_mean=f['learned'],
            k_points=f['k_points'],head_points=f['head_points'],**bb.map_arrays(km,'lnK'),**bb.map_arrays(hm,'head'),
            z=z,draw_indices=idx,head_val_disc_cdf_at_truth=cdf)
        for field,truth,grid in [('lnK',f['true'],km),('head',f['head_true'],hm)]:
            v[field+'_error']=grid[0]-truth
            v[field+'_abs_error']=np.abs(v[field+'_error'])
        save(out,**v)
        write(meta,timing)
        h,r=launch(f'{i}_{out.stem}',i,km[0],'benchmark')
        note(i,key,metrics(f['true'],km[0]),metrics(f['head_true'],hm[0]),r['mf6_rmse'])
    note('done',i)

if __name__=='__main__':
    assert not torch.cuda.is_initialized()
    net,st=forward()
    for i in REPS:replay_case(i,net,st)
    assert not torch.cuda.is_initialized()
    note('CPU matched replay complete')
