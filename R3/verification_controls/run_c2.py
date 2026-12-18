"""Fit the epoch-178 U-Net comparator controls for two distinct observation layouts."""
from __future__ import annotations

from sandbox import (A, C2, CK, F, ROOT, SIG, V, cuda_net, load_local, note, rd,
                     save, setupB, table)
from run_c3 import redirect, arrays
import numpy as np
import torch
import pyro
import pyro.distributions as dist
from pyro.infer import Predictive, SVI, Trace_ELBO
from pyro.infer.autoguide import AutoDiagonalNormal
from pyro.optim import Adam
from run_mf6_pilot_experiments import Config, UNetSmall


def load_v():
    return load_local(V / "run_vidgp_and_picd_benchmarks.py", redirect(C2))


# The original 20-draw SVI loop from WR_rebuild/scripts/run_mf6_pilot_experiments.py
# also returns both sample arrays here to allow independent summary checks.
def twenty(
    model: UNetSmall,
    x_template: np.ndarray,
    logk_true: np.ndarray,
    prior_mean_field: np.ndarray,
    head_true: np.ndarray,
    head_pts: np.ndarray,
    k_pts: np.ndarray,
    cfg: Config,
    stats: dict,
    kl_basis: torch.Tensor,
    kl_vals: torch.Tensor,
    device: torch.device,
    seed: int,
    use_head: bool,
) -> dict:
    pyro.clear_param_store()
    pyro.set_rng_seed(int(seed))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    basis = kl_basis.to(device)
    vals = kl_vals.to(device)
    sqrt_vals = torch.sqrt(torch.clamp(vals, min=1e-8))
    coeff_scale = cfg.residual_scale * sqrt_vals / torch.sqrt(torch.sum(vals) + 1e-8)
    h_idx = (torch.from_numpy(head_pts[:, 0]).long().to(device), torch.from_numpy(head_pts[:, 1]).long().to(device))
    k_idx = (torch.from_numpy(k_pts[:, 0]).long().to(device), torch.from_numpy(k_pts[:, 1]).long().to(device))
    head_obs = torch.from_numpy(head_true[head_pts[:, 0], head_pts[:, 1]]).float().to(device)
    k_obs = torch.from_numpy(logk_true[k_pts[:, 0], k_pts[:, 1]]).float().to(device)
    prior_mean = torch.from_numpy(prior_mean_field).float().to(device)
    x_base = torch.from_numpy(x_template.copy()).float().to(device)
    x_mean = torch.tensor(stats["x_mean"], device=device).float()
    x_std = torch.tensor(stats["x_std"], device=device).float()
    head_mean = torch.tensor(stats["head_mean"], device=device).float()
    head_std = torch.tensor(stats["head_std"], device=device).float()

    def forward_from_z(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logk = prior_mean + torch.sum((coeff_scale * z)[:, None, None] * basis, dim=0)
        x = x_base.clone()
        x[0] = logk
        n_channels = x_mean.shape[0]
        x[:n_channels] = (x[:n_channels] - x_mean[:, None, None]) / x_std[:, None, None]
        head_norm = model(x[None])[0, 0]
        head = head_norm * head_std + head_mean
        return logk, head

    def probabilistic_model():
        z = pyro.sample("z", dist.Normal(torch.zeros(cfg.kl_rank, device=device), torch.ones(cfg.kl_rank, device=device)).to_event(1))
        logk, head = forward_from_z(z)
        pyro.sample("k_obs", dist.Normal(logk[k_idx], cfg.logk_noise).to_event(1), obs=k_obs)
        if use_head:
            pyro.sample("h_obs", dist.Normal(head[h_idx], cfg.head_noise).to_event(1), obs=head_obs)
        pyro.deterministic("logk_field", logk)
        pyro.deterministic("head_field", head)

    guide = AutoDiagonalNormal(probabilistic_model)
    svi = SVI(probabilistic_model, guide, Adam({"lr": 0.035}), loss=Trace_ELBO())
    losses = []
    for step in range(1, cfg.svi_steps + 1):
        losses.append(float(svi.step()))
    predictive = Predictive(probabilistic_model, guide=guide, num_samples=cfg.posterior_samples, return_sites=("logk_field", "head_field"))
    post = predictive()
    logk_samples = post["logk_field"].detach().cpu().numpy()
    head_samples = post["head_field"].detach().cpu().numpy()
    logk_mean_post = logk_samples.mean(axis=0)
    logk_std_post = logk_samples.std(axis=0)
    head_mean_post = head_samples.mean(axis=0)
    return {
        "logk_mean": logk_mean_post,
        "logk_sd": logk_std_post, "head_sd": head_samples.std(axis=0),
        "k_draws": logk_samples, "h_draws": head_samples,
        "q025": np.quantile(logk_samples, .025, axis=0),
        "q975": np.quantile(logk_samples, .975, axis=0),
        "head_mean": head_mean_post,
        "loss_final": losses[-1],
        "loss_initial": losses[0],
    }


@torch.no_grad()
def replay_samples(v, ins, mu, kl, vae, vae_cfg, net, stats, key, backend):
    gpu, cpu, obs_tensors = backend.gpu, backend.cpu, backend.obs_tensors
    # Rebuild the full six-channel tensor independently of the optimization function.
    raw = gpu(ins["other"])
    xm, xs = (gpu(stats[t])[None, :, None, None] for t in ("x_mean", "x_std"))
    b, scale = kl
    ks, hs = [], []
    for z in gpu(v["z"]).split(20):
        if key == "vidgp":
            k = vae.decode(z)[:, 0] * vae_cfg["std"] + vae_cfg["mean"]
        else:
            k = gpu(mu) + ((z*scale) @ b).view(-1, 150, 150)
        x = torch.cat((k[:, None], raw.expand(len(z), -1, -1, -1)), dim=1)
        h = net((x - xm)/xs)[:, 0] * stats["head_std"] + stats["head_mean"]
        ks.append(k)
        hs.append(h)
    k, h = torch.cat(ks), torch.cat(hs)
    lo, hi = torch.quantile(k.double(), gpu([.025, .975]).double(), dim=0)
    arrays = dict(logk_mean=k.double().mean(0), logk_sd=k.double().std(0, correction=0),
                  q025=lo, q975=hi, head_mean=h.double().mean(0), head_sd=h.double().std(0, correction=0))
    err = {n: float(np.max(np.abs(cpu(a)-v[n]))) for n, a in arrays.items()}
    assert max(err.values()) < 5e-5, (key, err)
    if key == "randomized_map":
        assert v["ystar"].shape == (40, 531) and v["z0"].shape == (40, 64)
        ki, hi, _, _ = obs_tensors(ins)
        # Its objective used one 40-member batch, its summaries two batches of 20.
        kk = gpu(mu) + ((gpu(v["z"])*scale) @ b).view(-1, 150, 150)
        x = torch.cat((kk[:, None], raw.expand(40, -1, -1, -1)), dim=1)
        hh = net((x - xm)/xs)[:, 0] * stats["head_std"] + stats["head_mean"]
        pred = cpu(torch.cat([kk.flatten(1)[:, ki], hh.flatten(1)[:, hi]], 1))
        misfit = (pred.astype(float) - v["ystar"])/np.r_[np.full(231, .20), np.full(300, SIG)]
        obj = .5*((v["z"].astype(float)-v["z0"])**2).sum(1) + .5*(misfit**2).sum(1)
        np.testing.assert_allclose(obj, v["cost_final"], rtol=3e-5)
        assert np.all(v["cost_final"] < v["cost_initial"])
    return max(err.values())


def main():
    C2.mkdir(parents=True, exist_ok=True)
    v=load_v()
    c=load_local(A/'run_block_c_modern_baselines.py',redirect(C2))
    data=v.check_data()
    net,stats=cuda_net()
    for k,x in rd(A/'block_c_protocol.json')['checkpoint_stats'].items(): np.testing.assert_array_equal(stats[k],x)
    vae,cfg=v.load_vae(str(V/'convvae'))
    assert tuple(cfg['train_ids'])==v.TRAIN and len(v.TRAIN)==150 and cfg['epochs']==300 and cfg['beta']==.08
    lr=rd(V/'vi_tuning.json')['selected_lr']
    assert lr==.025
    config=v.pilot.make_config('journal_highcontrast_train')
    config.head_noise=SIG
    config.logk_noise=.20
    config.svi_steps=500
    config.posterior_samples=20
    config.kl_rank=64
    config.residual_scale=.18
    config.seed=20260625
    t=c.Target(net,stats,300)
    rmap=c.RandomizedMAP(t)
    recs=[]
    for layout,ids in v.LAYOUTS.items():
        base=arrays(A/f'block_c_inputs/{layout}/basis_{20260625 if layout==v.FIG else 20260926}_lc12.npz')
        orig_basis=(torch.from_numpy(base['basis']),torch.from_numpy(base['eigenvalues']))
        basis=(c.cuda(base['basis']).flatten(1),c.cuda(base['eigenvalues']))
        kl=v.basis(layout)
        for cid in ids:
            o=v.inputs(data,layout,cid)
            ins=arrays(A/f'block_c_inputs/{layout}/input_{cid:04d}.npz')
            mu=ins['idw' if layout==v.COMMON else 'learned']
            t.set_data(ins,mu,basis)
            t.sigma[231:].fill_(SIG)
            sigma=c.cpu(t.sigma).astype('f8')
            np.testing.assert_array_equal(sigma,np.r_[np.full(231,.20),np.full(300,SIG)].astype('f'))
            if layout==v.FIG:
                b=setupB()
                old=b.published_inputs(cid)
                for k in ('k_points','head_points','k_values','head_values'):np.testing.assert_array_equal(ins[k],old[k])
                np.testing.assert_array_equal(mu,old['prior_mean'])
                for k in ('basis','eigenvalues'):np.testing.assert_allclose(base[k],old[k],atol=1e-6,rtol=1e-6)
            if not recs:
                with torch.no_grad():
                    t.summarize(c.es_mda(t,45)[0])
                    rmap.objective()
                torch.cuda.synchronize()
            for key,offset in [('es_mda',200000),('randomized_map',300000),('vidgp',500000),('learned',0)]:
                if key=='learned' and layout==v.COMMON:continue
                p=v.fit_path(key,layout,cid)
                seed=20260927+37*cid+300+offset+400000*(layout==v.FIG)
                if key=='learned':seed=20260625+10*cid+231+300+1
                if not p.exists():
                    note('begin',layout,cid,key,seed)
                    if key=='learned':
                        start=v.timer()
                        obj=twenty(net,data['x'][cid],ins['true'],mu,ins['head_true'],o['head_points'],o['k_points'],
                                  config,stats,*orig_basis,v.DEVICE,seed=seed,use_head=True)
                        obj.update(seconds=v.timer()-start,fit_seed=seed)
                    elif key=='vidgp':
                        assert seed==v.fit_seed(layout,cid,key)
                        obj=v.DeepPrior(vae,cfg,net,stats,o,head_noise=SIG).optimize(seed,lr,steps=750)
                    else:
                        obj,dt=c.timed(t,lambda: c.es_mda(t,seed) if key=='es_mda' else rmap.run(seed))
                        obj.update(seconds=dt,fit_seed=seed)
                    c.save_npz(p,**obj,case_id=cid,method=key,layout=layout,epoch=178,sigma_h=SIG,sigma_k=.2)
                val=arrays(p)
                assert int(val['fit_seed'])==seed and float(val['sigma_h'])==SIG and int(val['epoch'])==178
                assert all(np.isfinite(x).all() for x in val.values() if x.dtype.kind in 'fi')
                audit={}
                if key=='learned':
                    assert val['k_draws'].shape==val['h_draws'].shape==(20,150,150)
                    for k,prefix in [('logk','k'),('head','h')]:
                        np.testing.assert_array_equal(val[k+'_mean'],val[prefix+'_draws'].mean(0))
                else:
                    assert val['z'].shape==((40 if key=='randomized_map' else 200),64)
                    with torch.no_grad():audit['max_summary_replay_difference']=replay_samples(val,o,mu,kl,vae,cfg,net,stats,key,v)
                if key=='es_mda':audit['max_gain_replay_difference']=c.es_audit(val,c.cpu(t.y).astype('f8'),sigma)
                if key=='randomized_map':
                    assert np.all(val['cost_final']<val['cost_initial'])
                    audit.update(improved_members=int((val['cost_final']<val['cost_initial']).sum()),median_initial=np.median(val['cost_initial']),median_final=np.median(val['cost_final']))
                if key=='vidgp':assert len(val['neg_elbo'])==750
                recs.append(dict(case_id=cid,layout=layout,method=key,seed=seed,seconds=float(val['seconds']),
                                 fields=p.relative_to(F).as_posix(),
                                 k_rmse=v.score(ins['true'],val['logk_mean'])[0],
                                 head_rmse=v.score(ins['head_true'],val['head_mean'])[0],
                                 **audit))
                table(C2/'new_fits.csv',recs)
                note('verified',len(recs),layout,cid,key,float(val['seconds']))
    assert len(recs)==57
    save(C2/'protocol.json',dict(sigma_h=SIG,sigma_k=.2,epoch=178,checkpoint=CK.relative_to(ROOT).as_posix(),vae=(V/'convvae.pt').relative_to(ROOT).as_posix(),vae_training=cfg,
         vi_lr=lr,vi_steps=750,es_mda_members=200,es_mda_inflation=[4]*4,randomized_map_members=40,
         randomized_map_steps=500,randomized_map_lr=.04,learned_draws=20,learned_steps=500,learned_lr=.035,
         layouts=v.LAYOUTS,peak_MiB=torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()