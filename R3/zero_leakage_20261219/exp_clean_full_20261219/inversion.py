from design import *
import torch,pyro,pyro.distributions as dist,torch.nn as nn,torch.nn.functional as F
from pyro.infer import Trace_ELBO
from pyro.infer.autoguide import AutoDiagonalNormal
from pyro.infer.autoguide.initialization import init_to_feasible,init_to_median
import run_mf6_pilot_experiments as pilot
from m1 import gpu_check
torch.set_num_threads(2)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
DEVICE=torch.device('cuda:0')
CFG=pilot.Config(**js(DATA/'config.json'))
N_ENS,N_ASSIM,N_MAP=200,4,40
NS,LR,RHO=40,.04,.18
names='cuda cpu Target capture_step reset_adam SVIFit timed'
a=defs(A_SRC,names,globals())
n=defs(NK_SRC,names,globals())
c=defs(C_SRC,names+' es_mda RandomizedMAP es_audit',globals())
vi=defs(V_SRC,'gpu cpu timer ConvVAE load_vae obs_tensors DeepPrior impose_bc HeadDecoder k_field check_picd independent_pde replay_samples',globals())
def basis(lc=12):
    v=npz(A/f'basis_20260926_lc{lc}.npz')
    assert int(v['seed'])==OBS_SEED and int(v['length'])==lc and v['basis'].shape==(64,150,150)
    return a.cuda(v['basis']).flatten(1),a.cuda(v['eigenvalues'])
def scaled(b):
    u,v=b
    return u,.18*v.clamp_min(1e-8).sqrt()/(v.sum()+1e-8).sqrt()
def observations(f):
    return dict(mu=f['idw'],other=f['x_other'],idw=f['idw'],k_points=f['k_points'],head_points=f['head_points'][:300],
                k_values=f['k_values'],head_values=f['head_values'][:300])
def check_sig(t,nk,nh,sig=.3,alpha=1.):
    np.testing.assert_array_equal(a.cpu(t.sigma),np.r_[np.full(nk,.2*alpha),np.full(nh,sig*alpha)].astype('f'))
def start():
    assert js('checks/design.json')['overlap']==0
    gpu_check()
    note('CUDA',torch.cuda.get_device_name(),torch.__version__,pyro.__version__)
    return network()
