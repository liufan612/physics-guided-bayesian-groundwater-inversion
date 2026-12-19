"""Chunk 3A. Same 750 reparameterized VI steps with one static CUDA step.
All methods execute one case at a time. The timing-only fit never replaces a score.
"""
from inversion import *
from chunk3a_timing import retime
import modern as mod
import gc,traceback

old_optimize=vi.DeepPrior.optimize

class VIEngine:
    def __init__(self,target):
        self.t=target
        self.ks=torch.full_like(target.kv,.20)
        self.hs=torch.full_like(target.hv,.30)
        self.lr=torch.tensor(.025,device=DEVICE)
        pyro.clear_param_store()
        self.guide=AutoDiagonalNormal(self.model,init_loc_fn=init_to_feasible,init_scale=.12)
        self.guide()
        self.raw=self.guide.scale.unconstrained()
        self.init=self.raw.detach().clone()
        assert torch.all(self.guide.loc==0)
        self.opt=torch.optim.Adam(self.guide.parameters(),lr=self.lr,capturable=True,fused=True)
        with pyro.validation_enabled(False):
            self.graph,self.loss=a.capture_step(self.step)
    def model(self):
        t=self.t
        z=pyro.sample('z',t.prior)
        k,h=t.fields(z)
        pyro.sample('obs_k',dist.Normal(k[0].index_select(0,t.ki),self.ks).to_event(1),obs=t.kv)
        pyro.sample('obs_h',dist.Normal(h[0].index_select(0,t.hi),self.hs).to_event(1),obs=t.hv)
    def step(self):
        self.opt.zero_grad(set_to_none=True)
        q=pyro.poutine.trace(self.guide).get_trace()
        p=pyro.poutine.trace(pyro.poutine.replay(self.model,trace=q)).get_trace()
        # Fully reparameterized Gaussian sites as in the original VI model.
        loss=q.log_prob_sum()-p.log_prob_sum()
        loss.backward()
        self.opt.step()
        return loss.detach()
    @torch.no_grad()
    def run(self,obj,seed,lr,steps):
        assert obj.vae is self.t.vae and obj.net is self.t.net
        for key in ('other','ki','hi','kv','hv'):
            getattr(self.t,key).copy_(getattr(obj,key))
        pyro.set_rng_seed(seed)
        self.guide.loc.zero_()
        self.raw.copy_(self.init)
        a.reset_adam(self.opt)
        # init_to_feasible is deterministic. One sample taken by initial guide().
        self.guide()
        rates=torch.tensor([lr*(.1+.9*min(1.,(steps-i)/(.4*steps))) for i in range(steps)],device=DEVICE)
        losses=torch.empty(steps,device=DEVICE)
        start=vi.timer()
        for i in range(steps):
            self.lr.copy_(rates[i])
            self.graph.replay()
            losses[i].copy_(self.loss)
        z=self.guide.get_posterior().sample((200,))
        vals=self.t.summarize(z)
        vals.update(neg_elbo=losses,loc=self.guide.loc,scale=self.guide.scale,z=z)
        sec=vi.timer()-start
        return dict(**{k:vi.cpu(v) for k,v in vals.items()},seconds=sec,fit_seed=seed,lr=lr)
engine=None
def fast_optimize(self,seed,lr,steps=750):
    global engine
    assert lr==.025 and steps==750
    if engine is None:
        # Check against the original single-case implementation, including the
        # learning-rate decay and draws. Reuse neither parameters nor Adam state.
        sample=old_optimize(self,seed,lr,steps=20)
        try:
            engine=VIEngine(self)
            check=engine.run(self,seed,lr,20)
            delta={k:float(np.max(np.abs(sample[k]-check[k]))) for k in ('loc','scale','z','logk_mean','head_mean','neg_elbo')}
            note('VI graph short replay',delta)
            write('checks/chunk3a_vi_short.json',delta)
            assert max(delta[k] for k in ['loc','scale','z','logk_mean','head_mean'])<5e-5
        except Exception:
            note('using original VI implementation',traceback.format_exc())
            engine=False
    if engine is False:return old_optimize(self,seed,lr,steps)
    return engine.run(self,seed,lr,steps)

def run():
    if not (D/'m2/idw_timing.json').exists():
        try:retime()
        except Exception:note('timing exception',traceback.format_exc())
        gc.collect()
        torch.cuda.empty_cache()
    vi.DeepPrior.optimize=fast_optimize
    mod.modern()
if __name__=='__main__':run()
