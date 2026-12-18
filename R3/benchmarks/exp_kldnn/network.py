"""Train-only empirical KL encoders and a dense latent-to-latent forward map."""
import math
import torch
from torch import nn

N, R = 150, 64


def pca(a, rank=R):
    """Centred snapshot PCA via the small sample covariance matrix in double precision."""
    mu = a.mean(0)
    a = a - mu
    d, v = torch.linalg.eigh(a @ a.T)
    d, v = d.flip(0), v.flip(1)
    assert d[rank-1] > 1.e-10
    modes = (v[:, :rank].T @ a) / d[:rank].sqrt()[:, None]
    return mu, modes, float(d[:rank].sum()/d.sum())


def cosine(n):
    i = torch.arange(n, dtype=torch.float64)
    c = torch.cos(torch.pi * i[:, None] * ((i+.5)/n)) * math.sqrt(2/n)
    c[0] /= math.sqrt(2.)
    return c


def geometry():
    """Deterministic projections use only grid geometry, never empirical test statistics."""
    c = cosine(N)
    u = torch.arange(N, dtype=torch.float64)/(N-1)
    # Linear mean lift and decaying cosine interpolation of left-edge fluctuations.
    # Deviations vanish at the right boundary. Explicitly enforce both edge columns.
    w = torch.arange(1, N, dtype=torch.float64)[:, None] * math.pi
    g = torch.exp(-w*u) * (1-torch.exp(-2*w*(1-u))) / (1-torch.exp(-2*w))
    wc = torch.cat(((1-u)[None, :], g))
    # 16 source/sink moments using sine columns and cosine rows.
    pairs = sorted((i*i+j*j, i, j) for i in range(7) for j in range(1, 8))[:16]
    q = torch.stack([c[i, :, None]*torch.sin(math.pi*j*u) for _, i, j in pairs]).flatten(1)
    weights = torch.tensor([1./r2 for r2, _, _ in pairs], dtype=torch.float64)
    return dict(cos=c, lift=wc, qproj=q, qweight=weights)


def known(other, p):
    """Boundary lift and 22 compact inputs from q and the two prescribed edges."""
    dtype = other.dtype
    l, r = other[:, 1, :, 0].double(), other[:, 2, :, -1].double()
    c = p["cos"]
    coeff = l @ c.T
    base = c.T @ (coeff[:, :, None] * p["lift"])
    base = base + r[:, :, None]*(1-p["lift"][0])
    base[:, :, 0], base[:, :, -1] = l, r
    q = other[:, 0].flatten(1).double() @ p["qproj"].T
    extra = torch.cat((coeff[:, :5], r.mean(1, keepdim=True), q), dim=1)
    return base.flatten(1).to(dtype), extra.to(dtype)


def fit_projections(x, h, smooth):
    """PCA, centring and scales see only the supplied fitting portion, before reflection."""
    x, h = x.double(), h.double()
    p = geometry()
    k = x[:, 0].flatten(1)
    k0 = k.mean(1, keepdim=True)
    anomaly = k - k0
    if smooth is None:
        _, proj, kfrac = pca(anomaly)
    else:
        # Low-pass restriction before KL analysis. The first component (DC) is separate.
        c = p["cos"]
        pairs = [(i,j) for i in range(10) for j in range(10) if i+j]
        spatial = torch.stack([c[i, :, None]*c[j]/((i*i+j*j)**smooth)
                               for i,j in pairs]).flatten(1)
        _, proj, kfrac = pca(anomaly @ spatial.T)
        proj = proj @ spatial
    # Compose the (differentiable) field -> 64 KL coordinates and scalar mean.
    proj = proj - proj.mean(1, keepdim=True)
    f = torch.cat((torch.full_like(proj[:1], 1./N**2), proj))
    score = k @ f.T
    scale = score.std(0, correction=0)
    scale[1:] = score[:, 1:].var(0, correction=0).mean().sqrt()
    p["kproj"] = f / scale[:, None]
    p["kshift"] = -(score.mean(0) / scale)
    base, extra = known(x[:, 1:], p)
    p["emean"] = extra.mean(0)
    # Even left-edge cosine coefficients and the right head have no physical
    # variation here. Do not amplify their numerical noise into input signal.
    sd = extra.std(0, correction=0)
    gain = torch.where(sd > 1.e-6, 1./sd, 0.)
    gain[1:5] *= .3
    gain[6:] *= 2.*p["qweight"]
    p["egain"] = gain
    residual = h.flatten(1) - base
    mean, modes, fraction = pca(residual)
    # Standardized latent targets, physical units recovered by a fixed linear decoder.
    std = ((residual-mean) @ modes.T).std(0, correction=0)
    p.update(hmean=mean, hproj=modes.T/std, hdecode=std[:, None]*modes)
    for key in ("hmean", "hdecode"):
        p[key].reshape(-1, N, N)[:, :, [0,-1]] = 0
    info = dict(k_fraction_in_projection_space=kfrac, head_residual_fraction=fraction,
                rank=R, input_dim=f.shape[0]+extra.shape[1], output_dim=R,
                constant_extra_indices=torch.where(gain == 0.)[0].tolist(),
                k_dimension_before_pca=N*N if smooth is None else len(pairs))
    return {key: (val if key in ("cos","lift","qproj") else val.float()).contiguous()
            for key, val in p.items()}, info


def features(k, other, p):
    base, extra = known(other, p)
    kcode = k.flatten(1) @ p["kproj"].T + p["kshift"]
    u = torch.cat((kcode, (extra - p["emean"])*p["egain"]), dim=1)
    return u, base + p["hmean"]


class DenseKL(nn.Module):
    """Dense stem, pre-normalized two-layer residual blocks, readout and linear skip."""
    def __init__(self, dim, width, dropout, blocks, activation):
        super().__init__()
        act = {"SiLU": nn.SiLU, "GELU": nn.GELU}[activation]
        self.in_layer = nn.Linear(dim, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                  act(), nn.Dropout(dropout), nn.Linear(width, width))
                                    for _ in range(blocks))
        self.out_layer = nn.Sequential(nn.LayerNorm(width), act(), nn.Linear(width, R))
        self.skip = nn.Linear(dim, R, bias=False)
        nn.init.zeros_(self.skip.weight)

    def forward(self, x):
        a = self.in_layer(x)
        for b in self.blocks:
            a = a + b(a)
        return self.skip(x) + self.out_layer(a)


def build(info, cfg):
    return DenseKL(info["input_dim"], **{key: cfg[key] for key in
                   ("width", "dropout", "blocks", "activation")}).to("cuda")


def predict(net, p, k, other):
    u, base = features(k, other, p)
    return (base + net(u) @ p["hdecode"]).view(-1, N, N)
