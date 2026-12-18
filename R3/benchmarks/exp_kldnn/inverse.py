"""Block C observation layouts and paired randomized MAP, with a frozen dense KL-DNN."""
from study import (OUT, AC, COMMON, FIG, LAYOUTS, IDS, SCENARIOS, dataset, cuda_setup,
                   write_json, npz, stamp)
from forward import frozen
from network import known, predict
from physical import pilot, CFG
from time import perf_counter

import numpy as np
import torch

NS, RANK, STEPS = 40, 64, 500
LR, RHO = .04, .18


def cuda(x):
    return torch.as_tensor(x, device="cuda")


def basis(layout):
    seed = 20260926 if layout == COMMON else 20260625
    name = f"basis_{seed}_lc12.npz"
    v = npz(AC / "block_c_inputs" / layout / name)
    assert int(v["seed"]) == seed and int(v["length"]) == 12
    if layout == COMMON:
        a = npz(AC / "block_a_inputs" / name)
        for key in ("basis", "eigenvalues"):
            np.testing.assert_array_equal(v[key], a[key])
    b, lam = cuda(v["basis"]).flatten(1), cuda(v["eigenvalues"])
    assert b.shape == (64, 22500) and bool((lam > 0).all())
    return b, RHO * lam.clamp_min(1e-8).sqrt() / (lam.sum()+1e-8).sqrt()


def inputs(layout, cid, x, h):
    """Check against full fields, then pass only observations, frozen prior and known inputs."""
    name = f"input_{cid:04d}.npz"
    c = npz(AC / "block_c_inputs" / layout / name)
    assert int(c["case_id"]) == cid and str(c["scenario"]) == SCENARIOS[cid//55]
    for k, ref in [("true", x[0]), ("head_true", h), ("x_other", x[1:])]:
        np.testing.assert_array_equal(c[k], ref)
    if layout == COMMON:
        a = npz(AC / "block_a_inputs" / name)
        for key in ("k_points", "head_points", "k_values", "head_values", "x_other", "idw"):
            np.testing.assert_array_equal(c[key], a[key])
        rng = np.random.default_rng(20260926 + 1009*IDS.index(cid))
        kp, hp = pilot.choose_obs(CFG, rng, 231), pilot.choose_obs(CFG, rng, 900)
        mu = c["idw"]
    else:
        rng = np.random.default_rng(20260625+919)
        for i in IDS:
            kp, hp = pilot.choose_obs(CFG, rng, 231), pilot.choose_obs(CFG, rng, 300)
            if i == cid:
                break
        mu = c["learned"]
    np.testing.assert_array_equal(c["k_points"], kp)
    np.testing.assert_array_equal(c["head_points"], hp)
    np.testing.assert_array_equal(c["k_values"], x[0][tuple(kp.T)])
    np.testing.assert_array_equal(c["head_values"], h[tuple(hp.T)])
    np.testing.assert_array_equal(c["idw"], pilot.idw_interpolate(kp, c["k_values"], CFG))
    assert kp.shape == (231, 2) and hp[:300].shape == (300, 2)
    return dict(mu=mu, k_points=kp, head_points=hp[:300], k_values=c["k_values"],
                head_values=c["head_values"][:300], other=c["x_other"])


class RandomizedMAP:
    def __init__(self, net, p, inputs, kl):
        self.net, self.p = net, p
        self.z = torch.zeros((NS, RANK), device="cuda", requires_grad=True)
        self.z0 = torch.zeros_like(self.z)
        self.y = torch.zeros(531, device="cuda")
        self.sigma = cuda([.20]*231 + [.30]*300)
        self.ystar = torch.zeros((NS, 531), device="cuda")
        self.b = torch.empty((RANK, 22500), device="cuda")
        self.scale = torch.empty(RANK, device="cuda")
        self.mu = torch.empty(22500, device="cuda")
        self.ki = torch.empty(231, dtype=torch.long, device="cuda")
        self.hi = torch.empty(300, dtype=torch.long, device="cuda")
        self.base = torch.empty(22500, device="cuda")
        self.extra = torch.empty((1, 22), device="cuda")
        self.opt = torch.optim.Adam([self.z], lr=LR, capturable=True, fused=True)
        self.set_case(inputs, kl)
        self.ystar.copy_(self.y)
        # Warm-up and graph capture are outside the timed protocol, as in Block C.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
            self.summarize()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.losses = self.step()

    @torch.no_grad()
    def set_case(self, inp, kl):
        self.b.copy_(kl[0])
        self.scale.copy_(kl[1])
        self.mu.copy_(cuda(inp["mu"]).flatten())
        for idx, pts in [(self.ki, inp["k_points"]), (self.hi, inp["head_points"])]:
            idx.copy_(cuda(150*pts[:, 0] + pts[:, 1]))
        self.y.copy_(cuda(np.concatenate((inp["k_values"], inp["head_values"]))))
        base, extra = known(cuda(inp["other"])[None], self.p)
        self.base.copy_(base[0] + self.p["hmean"])
        self.extra.copy_((extra - self.p["emean"])*self.p["egain"])

    def fields(self, z):
        # Keep the full differentiable chain from z through the field to the training PCA.
        k = self.mu + (z*self.scale) @ self.b
        kcode = k @ self.p["kproj"].T + self.p["kshift"]
        coeff = self.net(torch.cat((kcode, self.extra.expand(len(k), -1)), dim=1))
        return k, self.base + coeff @ self.p["hdecode"]

    def costs(self):
        k, h = self.fields(self.z)
        pred = torch.cat((k.index_select(1, self.ki), h.index_select(1, self.hi)), dim=1)
        res = (pred-self.ystar)/self.sigma
        return .5*(res.square().sum(1)+(self.z-self.z0).square().sum(1))

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        losses = self.costs()
        losses.sum().backward()
        self.opt.step()
        return losses.detach()

    @torch.no_grad()
    def summarize(self):
        k, h = self.fields(self.z)
        lo, hi = torch.quantile(k, cuda([.025,.975]), dim=0)
        out = dict(logk_mean=k.mean(0), logk_sd=k.std(0, correction=0), q025=lo, q975=hi,
                   head_mean=h.mean(0), head_sd=h.std(0, correction=0))
        return {key:v.view(150, 150) for key,v in out.items()}

    @torch.no_grad()
    def solve(self, seed):
        torch.cuda.synchronize()
        start = perf_counter()
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.z0.normal_(generator=g)
        self.ystar.normal_(generator=g).mul_(self.sigma).add_(self.y)
        self.z.copy_(self.z0)
        for v in self.opt.state[self.z].values():
            v.zero_()
        for i in range(STEPS):
            self.graph.replay()
            if i == 0:
                initial = self.losses.clone()
            if i == 450:
                at450 = self.losses.clone()
        out = dict(z=self.z, z0=self.z0, ystar=self.ystar, cost_initial=initial, cost_450=at450,
                   cost_final=self.costs(), **self.summarize())
        torch.cuda.synchronize()
        seconds = perf_counter()-start
        assert int(self.opt.state[self.z]["step"]) == STEPS
        values = {k:v.detach().cpu().numpy() for k, v in out.items()}
        assert all(np.isfinite(v).all() for v in values.values())
        return values, seconds


def check_fit(layout, cid, seed, inp, kl, values, net, p):
    b, scale = kl
    # Independent full-field network code, outside graph capture. Check the initial and
    # final losses using gathers from the archived observation coordinates.
    ki, hi = (tuple(a.T) for a in (inp["k_points"], inp["head_points"]))
    z0 = cuda(values["z0"])
    ys = cuda(values["ystar"])
    out = {}
    for key, tag in [("z0","initial"), ("z","final")]:
        z = cuda(values[key]).requires_grad_(True)
        k = cuda(inp["mu"]) + ((z*scale) @ b).reshape(NS,150,150)
        h = predict(net, p, k, cuda(inp["other"])[None].expand(NS,-1,-1,-1))
        dh = (h[:,hi[0],hi[1]]-ys[:,231:])/.30
        dk = (k[:,ki[0],ki[1]]-ys[:,:231])/.20
        costs = .5*dh.square().sum(1)+.5*dk.square().sum(1)+.5*(z-z0).square().sum(1)
        replay = costs.detach().cpu().numpy()
        np.testing.assert_allclose(replay, values["cost_"+tag], rtol=1e-5, atol=1e-4)
        out["max_cost_relative_error_"+tag] = float(np.max(np.abs(replay/values["cost_"+tag]-1)))
        if key == "z0":
            grad, = torch.autograd.grad(.5*dh.square().sum(), z)
            norms = grad.norm(dim=1)
            assert torch.isfinite(norms).all() and torch.all(norms>0)
            out["min_initial_head_gradient_norm"] = float(norms.min())
    k, h = k.detach().cpu().numpy(), h.detach().cpu().numpy()
    for tag, samples in (("logk",k), ("head",h)):
        np.testing.assert_allclose(samples.mean(0,dtype=float), values[tag+"_mean"], atol=1.e-5, rtol=0)
        np.testing.assert_allclose(samples.std(0,dtype=float), values[tag+"_sd"], atol=1.e-5, rtol=0)
    q = np.quantile(k.astype(float), [.025, .975], axis=0)
    np.testing.assert_allclose(q, np.array([values["q025"],values["q975"]]), atol=2.e-6, rtol=0)
    first, fin, last = (values[t].astype(float) for t in ("cost_initial","cost_final","cost_450"))
    return dict(adam_steps=STEPS, decreased=int(np.sum(first>fin)),
                initial_mean=float(first.mean()), final_mean=float(fin.mean()),
                last50_max_relative_change=float(np.max(np.abs((last-fin)/last))),
                prior_sample_sd=float(z0.std()), standardized_perturbation_sd=float(
                    np.std((values["ystar"] - np.r_[inp["k_values"],inp["head_values"]])
                           /np.repeat([.2,.3],[231,300]))), **out)


def main():
    env = cuda_setup()
    net, p = frozen()
    start = stamp()
    x, h = dataset(IDS)
    (OUT/"fits").mkdir(exist_ok=True)
    tasks = []
    for layout, ids in LAYOUTS.items():
        kl = basis(layout)
        for cid in ids:
            i = IDS.index(cid)
            inp = inputs(layout, cid, x[i], h[i])
            seed = 20260927 + 37*cid + 300 + 300000 + (400000 if layout == FIG else 0)
            tasks.append((layout, cid, seed, inp, kl))
    fit = RandomizedMAP(net, p, *tasks[0][3:])
    # Complete random-generator, quantile and graph warmup on disposable state.
    fit.solve(45)
    rows = []
    torch.cuda.reset_peak_memory_stats()
    for layout, cid, seed, inp, kl in tasks:
        fit.set_case(inp, kl)
        values, seconds = fit.solve(seed)
        diag = check_fit(layout, cid, seed, inp, kl, values, net, p)
        path = f"fits/{layout}_{cid:04d}.npz"
        np.savez(OUT/path, **values, case_id=cid, fit_seed=seed, layout=layout, seconds=seconds,
                 k_points=inp["k_points"], head_points=inp["head_points"], k_values=inp["k_values"],
                 head_values=inp["head_values"], prior_mean=inp["mu"])
        rows.append(dict(layout=layout, case_id=cid, fit_seed=seed, seconds=seconds, fit=path, **diag))
        print(layout, cid, "s", seconds, "decreased", diag["decreased"],
              "last 50 max rel", diag["last50_max_relative_change"], flush=True)
    assert all(torch.equal(t.cpu(), w) for t,w in zip(net.state_dict().values(),
            torch.load(OUT/"kldnn.pt", map_location="cpu", weights_only=True)["weights"].values()))
    write_json("inversions.json", dict(start=start, end=stamp(), environment=env, members=NS, steps=STEPS, lr=LR,
               noise_ln_k=.2, noise_h_m=.3, rho=RHO, rank=RANK, correlation_cells=12, n_inducing=900,
               k_obs=231, head_obs=300, frozen_weights_unchanged=True, observations="archived grid values",
               peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20, runs=rows))


if __name__ == "__main__":
    main()
