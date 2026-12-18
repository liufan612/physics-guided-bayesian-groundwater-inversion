"""Four-step ES-MDA using the archived U-Net and the published observation layouts."""
import os
from run_vidgp_and_picd_benchmarks import (
    npz, np, torch, DEVICE, RANK, CFG, OUT, AC, COMMON, FIG, LAYOUTS,
    check_data, surrogate, stresses, run_mf6, inputs, gpu as cuda, timer, cpu,
)

N_ENS, N_ASSIM = 200, 4


class Target:
    """Static device buffers let all fits of the same shape reuse one captured GPU step."""
    def __init__(self, model, stats, nh):
        self.model, self.nh = model, nh
        self.xm = cuda(np.array(stats["x_mean"], np.float32))[:, None, None]
        self.xs = cuda(np.array(stats["x_std"], np.float32))[:, None, None]
        self.hm, self.hs = stats["head_mean"], stats["head_std"]
        self.other = torch.zeros((5, 150, 150), device=DEVICE)
        self.mu = torch.zeros(22500, device=DEVICE)
        self.basis = torch.zeros((64, 22500), device=DEVICE)
        self.scale = torch.ones(64, device=DEVICE)
        self.ki = torch.zeros(231, dtype=torch.long, device=DEVICE)
        self.hi = torch.zeros(nh, dtype=torch.long, device=DEVICE)
        self.y = torch.zeros(231 + nh, device=DEVICE)
        self.sigma = torch.ones_like(self.y)
        self.k_basis = torch.zeros((64, 231), device=DEVICE)
        self.k_mu = torch.zeros(231, device=DEVICE)

    @torch.no_grad()
    def set_data(self, ins, mu, basis, rho=.18, alpha=1.):
        b, v = basis
        self.basis.copy_(b)
        self.scale.copy_(rho * v.clamp_min(1e-8).sqrt() / (v.sum() + 1e-8).sqrt())
        self.mu.copy_(cuda(mu).flatten())
        self.other.copy_((cuda(ins["x_other"]) - self.xm[1:]) / self.xs[1:])
        for idx, pts in [(self.ki, ins["k_points"]), (self.hi, ins["head_points"][:self.nh])]:
            idx.copy_(cuda(pts[:, 0] * 150 + pts[:, 1]))
        self.k_basis.copy_(self.basis[:, self.ki])
        self.k_mu.copy_(self.mu[self.ki])
        self.y[:231].copy_(cuda(ins["k_values"]))
        self.y[231:].copy_(cuda(ins["head_values"][:self.nh]))
        self.sigma[:231].fill_(.20 * alpha)
        self.sigma[231:].fill_(.30 * alpha)

    def head(self, k):
        x0 = (k.reshape(-1, 1, 150, 150) - self.xm[0]) / self.xs[0]
        x = torch.cat((x0, self.other.expand(len(k), -1, -1, -1)), dim=1)
        return (self.model(x)[:, 0] * self.hs + self.hm).flatten(1)

    def fields(self, z):
        k = self.mu + (z * self.scale) @ self.basis
        return k, self.head(k)

    def obs(self, z):
        if not self.nh:  # No head gradient. Propagate all draws through the network after fitting.
            return self.k_mu + (z * self.scale) @ self.k_basis
        k, h = self.fields(z)
        return torch.cat((k.index_select(1, self.ki), h.index_select(1, self.hi)), dim=1)

    @torch.no_grad()
    def summarize(self, z):
        parts = [self.fields(chunk) for chunk in z.split(20)]
        k, h = (torch.cat(t) for t in zip(*parts))
        lo, hi = torch.quantile(k, torch.tensor([.025, .975], device=DEVICE), dim=0)
        grid = dict(logk_mean=k.mean(0), logk_sd=k.std(0, correction=0), q025=lo, q975=hi,
                    head_mean=h.mean(0), head_sd=h.std(0, correction=0))
        return {key: val.view(150, 150) for key, val in grid.items()}


@torch.no_grad()
def es_mda(t, seed):
    """Whitened observation anomalies D and latent anomalies X, both member-major.

    E @ (D.T D + (Ne-1) alpha I)^-1 @ D.T @ X is evaluated by the
    equivalent Ne by Ne solve. The perturbations and predictions change at every update.
    """
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    z = torch.randn(N_ENS, RANK, generator=rng, device=DEVICE)
    inflation = 4.
    reg = torch.eye(N_ENS, dtype=torch.float64, device=DEVICE) * ((N_ENS-1)*inflation)
    trajectory, obs_path, noise = [z], [], []
    for _ in range(N_ASSIM):
        yhat = torch.cat([t.obs(part) for part in z.split(20)])
        eps = torch.randn(yhat.shape, generator=rng, device=DEVICE)
        x = z.double()
        x = x - x.mean(0)
        y = yhat.double() / t.sigma
        d = y - y.mean(0)
        e = (t.y.double() - yhat.double()) / t.sigma + inflation**.5 * eps
        delta = (e @ d.T) @ torch.linalg.solve(d @ d.T + reg, x)
        z = (z + delta).float()
        trajectory.append(z)
        obs_path.append(yhat)
        noise.append(eps)
    return z, dict(trajectory=torch.stack(trajectory), yhat_path=torch.stack(obs_path),
                   standard_noise=torch.stack(noise))


def main():
    os.chdir(OUT)
    data = check_data()
    stress = stresses(data)
    target = Target(*surrogate(), nh=300)
    for layout, ids in LAYOUTS.items():
        base = AC / "block_c_inputs" / layout
        seed = 20260926 if layout == COMMON else 20260625
        basis = npz(base / f"basis_{seed}_lc12.npz")
        kl = cuda(basis["basis"]).flatten(1), cuda(basis["eigenvalues"])
        folder = OUT / "fields" / layout
        folder.mkdir(parents=True, exist_ok=True)
        for cid in ids:
            inputs(data, layout, cid)  # Verify the sparse input against the generation stream.
            sample = npz(base / f"input_{cid:04d}.npz")
            target.set_data(sample, sample["idw" if layout == COMMON else "learned"], kl)
            if cid == ids[0]:
                target.summarize(es_mda(target, 45)[0])
            fit_seed = 20260927 + 37 * cid + 300 + 200000 + 400000 * (layout == FIG)
            start = timer()
            z, path = es_mda(target, fit_seed)
            fields = target.summarize(z)
            elapsed = timer() - start
            values = {name: cpu(tensor) for name, tensor in dict(z=z, **path, **fields).items()}
            name = f"es_mda_{cid:04d}"
            h, seconds, workspace = run_mf6(values["logk_mean"], stress[cid], name)
            np.savez_compressed(folder / (name + ".npz"), **values, mf6_head=h, mf6_seconds=seconds,
                                workspace=workspace, fit_seed=fit_seed, seconds=elapsed)
            print(layout, cid, "seconds", elapsed, flush=True)


if __name__ == "__main__":
    main()
