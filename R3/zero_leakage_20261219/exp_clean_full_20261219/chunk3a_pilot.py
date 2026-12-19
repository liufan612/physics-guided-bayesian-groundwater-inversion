"""Training-only check of the three prespecified VI learning rates. No test fits."""
from inversion import *
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
torch.set_num_threads(2)
def run():
    valid=104
    pilot_seed=20261215
    assert valid in TRAIN and not set(TEST)&set(TRAIN)
    cfg=pilot.make_config('journal_highcontrast_train')
    rng=np.random.default_rng(pilot_seed+valid)
    kp=pilot.choose_obs(cfg,rng,231)
    hp=pilot.choose_obs(cfg,rng,300)
    with np.load(DATA/'data/mf6_pilot_dataset.npz') as x:
        assert x['split'][valid]=='train'
        obs=dict(k_points=kp,head_points=hp,other=x['x'][valid,1:],k_values=x['logk'][valid][tuple(kp.T)],head_values=x['head'][valid][tuple(hp.T)])
    cpu=torch.device('cpu')
    mod=defs(V_SRC,'gpu cpu ConvVAE load_vae obs_tensors DeepPrior vi_diagnostics',dict(globals(),DEVICE=cpu,timer=time.perf_counter))
    vae,vc=mod.load_vae(str(VP/'pilot_vae_080_aug'))
    assert not set(vc['train_ids'])&set(TEST+[valid]) and len(vc['train_ids'])==135
    ck=torch.load(OLD/'forward150.pt',map_location='cpu',weights_only=True)
    assert ck['fit_ids']==TRAIN and ck['epoch']==144
    net=pilot.UNetSmall(base=32)
    net.load_state_dict(ck['model'])
    net.eval().requires_grad_(False).to(memory_format=torch.channels_last)
    target=mod.DeepPrior(vae,vc,net,ck['stats'],obs)
    rows_=[]
    for rate in [.025,.055,.100]:
        result=target.optimize(pilot_seed,rate,steps=750)
        item=dict(lr=rate,**mod.vi_diagnostics(result))
        rows_.append(item)
        note('training case 104',item)
    assert not torch.cuda.is_initialized()
    write('checks/chunk3a_vi_training_control.json',dict(pilot_case=valid,seed=pilot_seed,device='cpu',forward='forward150.pt',
        forward_training_ids=ck['fit_ids'],vae_pilot_ids=vc['train_ids'],pilots=rows_,min_last50_lr=min(rows_,key=lambda x:x['final50'])['lr'],protocol_lr=.025))
if __name__=='__main__':run()
