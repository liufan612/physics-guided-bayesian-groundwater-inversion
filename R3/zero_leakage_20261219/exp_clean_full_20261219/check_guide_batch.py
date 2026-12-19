"""Compare the vectorized update against the serial Pyro SVI update."""
from guide_batch import *
import guides,run_mf6_pilot_experiments as pilot

def compare(targets,heads,nstep,seeds):
    dev=targets[0].device
    eps=noise(dev,nstep,seeds)
    engine=Fits(targets,heads,seeds)
    losses=[]
    with pyro.validation_enabled(False):
        for e in eps:
            losses.append(engine.advance(e).detach().cpu().numpy())
    losses=np.stack(losses)
    data=[]
    for ii,t in enumerate(targets):
        for si,seed in enumerate(seeds):
            for fi,family in enumerate(FAMILIES):
                pyro.clear_param_store()
                pyro.set_rng_seed(seed)
                model,guide=make_guide(t,heads,family)
                opt=ClippedAdam({'lr':.035,'lrd':.1**(1/1500),'clip_norm':10.})
                svi=SVI(model,guide,opt,Trace_ELBO())
                serial=np.array([svi.step() for _ in range(nstep)])
                q=guide.get_posterior()
                v=engine.guides[fi].get_posterior()
                j=ii*len(seeds)+si
                stats=dict(heads=heads,seed=seed,guide=family,steps=nstep,
                    max_loss_delta=float(np.abs(losses[:,ii,si*2+fi]-serial).max()),
                    max_mean_delta=float((v.mean[j]-q.mean).detach().abs().max()),
                    max_sd_delta=float((v.stddev[j]-q.stddev).detach().abs().max()))
                if fi:stats['max_cov_delta']=float((v.covariance_matrix[j]-q.covariance_matrix).detach().abs().max())
                data.append(stats)
                note(stats)
    return data

def cpu():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
    guides.DEV=torch.device('cpu')
    torch.set_num_threads(1)
    obj=torch.load(OLD/'forward150.pt',weights_only=True,map_location='cpu')
    assert obj['fit_ids']==TRAIN
    net=pilot.UNetSmall(base=32)
    net.load_state_dict(obj['model'])
    net.eval().requires_grad_(False)
    st=obj['stats']
    cases=[task(net,st,i,False,'idw') for i in REPS]
    records=compare(cases,0,6,[11,22])
    records+=compare([task(net,st,160,True,'learned')],300,4,[11,33])
    for row in records:
        assert row['max_mean_delta']<.001 and row['max_sd_delta']<.001 and row['max_loss_delta']<.05, row
    write('checks/guide_batch_cpu_check.json',records)
if __name__=='__main__':cpu()
