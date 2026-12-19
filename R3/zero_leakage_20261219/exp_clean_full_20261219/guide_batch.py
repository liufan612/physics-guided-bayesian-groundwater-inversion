"""Optional vectorized path for guides.py. Each row has its own Pyro parameters
and Adam moments. No minibatching of measurements or sharing fitted parameters.
"""
from guides import *
from pyro.optim.clipped_adam import ClippedAdam as ClippedAdamImpl

FAMILIES=('diagonal','fullrank')
SEED_LIST=(11,22,33)
SETTINGS=(('table2','learned',300),('table2','idw',300),
          ('common','idw',300),('common','idw',0))

def time_limit():
    cfg=D/'checks/chunk2_time.json'
    if os.environ.get('CHUNK2_LIMIT')=='1' and cfg.exists():
        if time.time()>=js(cfg)['stop_epoch']:
            raise TimeoutError('Chunk 2 time budget')

def noise(device,nstep,seeds=SEED_LIST):
    # One identical 64-vector per seed for the matching cases and families.
    samples=[]
    for seed in seeds:
        pyro.set_rng_seed(seed)
        samples.append(torch.stack([torch.randn(64,device=device) for _ in range(nstep)]))
    return torch.stack(samples,dim=1)

def expand_guide(t,heads,family,size):
    # The original model prototype has just one unobserved vector (z).
    pyro.clear_param_store()
    _,g=make_guide(t,heads,family)
    g._setup_prototype()
    assert g.latent_dim==64 and list(g.prototype_trace.stochastic_nodes)==['z']
    for p in g.parameters():
        p.data=p.detach().unsqueeze(0).expand(size,*p.shape).clone()
    return g

class Fits:
    def __init__(self,targets,heads,seeds=SEED_LIST):
        t=targets[0]
        self.targets=targets
        self.dev=t.device
        self.net=t.surrogate
        self.heads=heads
        self.seeds=seeds
        self.nt=len(targets)
        self.ns=len(seeds)
        self.n=self.nt*self.ns
        self.guides=[expand_guide(t,heads,family,self.n) for family in FAMILIES]
        self.params=[p for g in self.guides for p in g.parameters()]
        assert len(self.params)==5
        self.opt=ClippedAdamImpl(self.params,lr=.035,lrd=.1**(1/1500),clip_norm=10.)
        self.eps=torch.zeros(self.ns,64,device=t.device)
        self.basis=torch.stack([u.basis.flatten(1) for u in targets])
        self.coef=torch.stack([u.coefficient_scale for u in targets])[:,None,:]
        self.prior=torch.stack([u.prior_mean.flatten() for u in targets])[:,None,:]
        self.kidx=torch.stack([u.k_rows*150+u.k_cols for u in targets])[:,None,:].expand(-1,2*self.ns,-1)
        self.kobs=torch.stack([u.k_observed for u in targets])[:,None,:]
        if not heads:
            self.basis=self.basis.gather(2,self.kidx[:,:1].expand(-1,64,-1))
            self.prior=self.prior.gather(2,self.kidx[:,:1])
        if heads:
            self.hidx=torch.stack([u.h_rows*150+u.h_cols for u in targets])[:,None,:].expand(-1,2*self.ns,-1)
            self.hobs=torch.stack([u.h_observed for u in targets])[:,None,:]
            assert self.hidx.shape[-1]==heads
            # Only fixed auxiliary channels are carried forward from the template.
            aux=torch.stack([u.x_base[1:].clone() for u in targets])
            aux[:,:len(t.x_mean)-1]=(aux[:,:len(t.x_mean)-1]-t.x_mean[1:,None,None])/t.x_std[1:,None,None]
            self.aux=aux.repeat_interleave(self.ns*2,dim=0).contiguous(memory_format=torch.channels_last)
            self.xm,self.xs=t.x_mean[0],t.x_std[0]
            self.hm,self.hs=t.head_mean,t.head_std

    def loss_grad(self):
        # Reparameterized one-particle Trace_ELBO for these Gaussian sites.
        # All z sites are real, so the transform log-Jacobian is zero.
        qd,qf=(g.get_posterior() for g in self.guides)
        e=self.eps.repeat(self.nt,1)
        zd=qd.mean+qd.base_dist.scale*e
        zf=qf.loc+(qf.scale_tril@e.unsqueeze(-1)).squeeze(-1)
        z=torch.stack((zd,zf),1).reshape(self.nt,2*self.ns,64)
        logq=torch.stack((qd.log_prob(zd),qf.log_prob(zf)),1).reshape(self.nt,-1)
        logp=dist.Normal(torch.zeros_like(z),torch.ones_like(z)).log_prob(z).sum(-1)
        k=self.prior+torch.bmm(z*self.coef,self.basis)
        logp=logp+dist.Normal(k.gather(2,self.kidx) if self.heads else k,.2).log_prob(self.kobs).sum(-1)
        if self.heads:
            xx=(k.reshape(-1,1,150,150)-self.xm)/self.xs
            x=torch.cat((xx,self.aux),1).contiguous(memory_format=torch.channels_last)
            h=self.net(x).reshape(self.nt,2*self.ns,22500)
            hh=h.gather(2,self.hidx)*self.hs+self.hm
            logp=logp+dist.Normal(hh,.3).log_prob(self.hobs).sum(-1)
        loss=logq-logp
        grad=torch.autograd.grad(loss.sum(),self.params)
        return loss.detach(),grad

    def advance(self,noise_t):
        self.eps.copy_(noise_t)
        if getattr(self,'graph',None) is None:
            loss,grad=self.loss_grad()
        else:
            self.graph.replay()
            loss,grad=self.static
        for p,g in zip(self.params,grad):
            p.grad=g
        self.opt.step()
        return loss

    def capture(self):
        # Only capture the deterministic gradient. Warmup never updates Adam.
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.loss_grad()
        torch.cuda.current_stream().wait_stream(stream)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            self.static=self.loss_grad()
        self.graph=g

    @torch.no_grad()
    def run(self,eps,labels):
        sync=torch.cuda.synchronize if self.dev.type=='cuda' else lambda:None
        if self.dev.type=='cuda':
            with torch.enable_grad(),pyro.validation_enabled(False):
                try:
                    self.capture()
                except RuntimeError as exc:
                    note('Graph unavailable; using eager gradients',exc)
                    sync()
        stats=[[] for _ in range(2*self.n)]
        exact_refs=[exact(t) for t in self.targets] if not self.heads else None
        losses=torch.empty((1500,self.nt,self.ns*2),device=self.dev)
        sync()
        start=time.perf_counter()
        for step in range(1,1501):
            if getattr(self,'graph',None) is None:
                with torch.enable_grad(),pyro.validation_enabled(False):
                    losses[step-1].copy_(self.advance(eps[step-1]).detach())
            else:losses[step-1].copy_(self.advance(eps[step-1]))
            if step%50==0:
                sync()
                if step==50 or step%500==0:
                    note('guided fits',2*self.n,'step',step,'batch elapsed',round(time.perf_counter()-start,3))
                if step%500:time_limit()
            if step%500:continue
            wall=time.perf_counter()-start
            recent=losses[step-100:step].cpu().numpy().astype(float).mean(0).ravel()
            final=[]
            for family,guide in enumerate(self.guides):
                q=guide.get_posterior()
                mus=q.mean
                covs=torch.diag_embed(q.variance) if family==0 else q.covariance_matrix
                for j in range(self.n):
                    ti,si=divmod(j,self.ns)
                    t=self.targets[ti]
                    k=2*j+family
                    mu,cov=mus[j].detach(),covs[j].detach()
                    row,mean,sd=moments(t,mu,cov)
                    row.update(step=step,seconds=wall,batch_fits=2*self.n,device=self.dev.type,
                               time_scope='shared batch wall seconds',loss_last100_mean=float(recent[k]))
                    if not self.heads:
                        em,ec,ed=exact_refs[ti]
                        ref=ed if family==0 else ec
                        row.update(cov_relative_error=float(torch.linalg.norm(cov-ref)/torch.linalg.norm(ref)),
                                   mean_rmse_to_exact=float((mu-em).square().mean().sqrt()))
                    stats[k].append(row)
                    if step==1500:
                        torch.manual_seed(self.seeds[si]+12345)
                        single=(dist.Normal(mu,q.base_dist.scale[j]).to_event(1) if not family
                                else dist.MultivariateNormal(mu,scale_tril=q.scale_tril[j]))
                        zz=single.sample((256,))
                        final.append((k,mu,cov,mean.reshape(150,150),sd.reshape(150,150),zz.detach()))
            checkpoints=[]
            for k,label in enumerate(labels):
                checkpoints.append({**label,**stats[k][-1]})
            block=Path(labels[0]['fields']).stem
            table(M1/f'guide_progress/{block}_{self.dev.type}_step{step}.csv',checkpoints)
            time_limit()
        assert torch.isfinite(losses).all()
        return stats,losses.reshape(1500,-1).cpu().numpy().astype(float),sorted(final)

def details(layout,prior,heads,idx):
    i=REPS[idx//6]
    seed=SEED_LIST[(idx//2)%3]
    family=FAMILIES[idx%2]
    out=DEST/f'{layout}_{prior}_{i}_h{heads}_{seed}_{family}.npz'
    return dict(case=i,layout=layout,prior=prior,heads=heads,seed=seed,guide=family,fields=out.relative_to(D).as_posix())

@torch.no_grad()
def finish(targets,fit,labels,nseed):
    stats,losses,final=fit
    allrows=[]
    for k,mu,cov,mean,sd,zz in final:
        t=targets[k//(nseed*2)]
        info=labels[k]
        dest=D/info['fields']
        for row in stats[k]:row.update(info)
        # Same 256 samples and forward150 head draws as the serial diagnostic.
        parts=[]
        def hook(_,a,h):parts.append(h[:,0]*t.head_std+t.head_mean)
        handle=t.surrogate.register_forward_hook(hook)
        try:hmean,count=t.predict_heads(zz.cpu().numpy(),batch_size=16)
        finally:handle.remove()
        hs=torch.cat(parts)
        assert count==len(hs)==256
        ht=t.head_true.cpu().numpy()
        hsd=hs.std(0,correction=0).cpu().numpy()
        lo,hi=torch.quantile(hs.double(),torch.tensor([.025,.975],device=t.device,dtype=torch.double),dim=0).cpu().numpy()
        stats[k][-1].update(head_rmse_m=metrics(ht,hmean)[0],head_r2=metrics(ht,hmean)[1],head_sd=float(hsd.mean()),
            head_qcoverage=float(((lo<=ht)&(ht<=hi)).mean()),head_gcoverage=float((np.abs(hmean-ht)<=1.96*hsd).mean()))
        save(dest,mu=mu.cpu().numpy(),covariance=cov.cpu().numpy(),z=zz.cpu().numpy(),logk_mean=mean.cpu().numpy(),
             logk_sd=sd.cpu().numpy(),logk_error=(mean-t.logk_true).cpu().numpy(),head_mean=hmean,head_sd=hsd,
             head_error=hmean-ht,head_q025=lo,head_q975=hi,losses=losses[:,k])
        write(dest.with_suffix('.json'),stats[k])
        allrows.extend(stats[k])
        time_limit()
    return allrows

def run_batched():
    torch.set_num_threads(4)
    gpu_check()
    net,st=network()
    eps=noise(DEV,1500)
    allrows=[]
    batches=[(SETTINGS[:2],(j,)) for j in range(3)]+[((setting,),(0,1,2)) for setting in SETTINGS[2:]]
    for settings,ids in batches:
        time_limit()
        heads=settings[0][2]
        labels=[details(*setting,ci*6+2*j+fam) for setting in settings for ci in range(3) for j in ids for fam in (0,1)]
        outputs=[D/label['fields'] for label in labels]
        if all(out.is_file() and out.with_suffix('.json').is_file() for out in outputs):
            for k,out in enumerate(outputs):
                data=js(out.with_suffix('.json'))
                assert [x['step'] for x in data]==[500,1000,1500] and all(data[-1][a]==b for a,b in labels[k].items())
                allrows.extend(data)
            continue
        note('begin batch',settings,ids)
        targets=[task(net,st,i,layout=='table2',prior) for layout,prior,_ in settings for i in REPS]
        net.to(memory_format=torch.channels_last)
        engine=Fits(targets,heads,[SEED_LIST[j] for j in ids])
        result=engine.run(eps[:,list(ids)],labels)
        del engine
        allrows.extend(finish(targets,result,labels,len(ids)))
        table(M1/'guide_fits.csv',allrows)
        gpu_check()
    assert len(allrows)==216
    write(M1/'guide_fits.json',allrows)
    note('72 fits complete')

def cpu_control():
    """IDW, no head conditioning. Stage the exact K-only diagnostic on CPU."""
    import guides
    from replay_cpu import forward
    global DEV
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    torch.set_num_threads(1)
    guides.DEV=DEV=torch.device('cpu')
    net,st=forward()
    targets=[task(net,st,i,False,'idw') for i in REPS]
    settings=SETTINGS[-1]
    labels=[details(*settings,k) for k in range(18)]
    engine=Fits(targets,0)
    stats,losses,final=engine.run(noise(DEV,1500),labels)
    prefix=M1/'guide_progress'/'common_idw_konly_cpu'
    save(prefix.with_suffix('.npz'),losses=losses,mu=np.stack([r[1].numpy() for r in final]),
         covariance=np.stack([r[2].numpy() for r in final]),logk_mean=np.stack([r[3].numpy() for r in final]),
         logk_sd=np.stack([r[4].numpy() for r in final]),z=np.stack([r[5].numpy() for r in final]))
    data=[]
    for k,label in enumerate(labels):
        item={**label,**stats[k][-1]}
        item.update(fields=prefix.with_suffix('.npz').relative_to(D).as_posix(),index=k)
        data.append(item)
    table(prefix.with_suffix('.csv'),data)
    write(prefix.with_suffix('.json'),data)
    assert not torch.cuda.is_initialized()
    note('K-only 18 diagnostic fits complete. Head postprocessing separate.')

