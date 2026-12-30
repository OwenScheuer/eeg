"""EEGNet-8,2 (Lawhern et al. 2018), after github.com/vlawhern/arl-eegmodels, rescaled from 128 to 160 Hz so filters and pools span the same time.
Many independent networks are run side by side: every tensor starts with a model axis m."""
import torch
from scipy.fft import next_fast_len
import torch.nn.functional as f

F1, DEPTH, F2, KERNEL, KERNEL2, POOL1, POOL2 = 8, 2, 16, 80, 20, 5, 10     # published at 128 Hz: 64, 16, 4, 8
MAX_SPATIAL, MAX_DENSE, BN_KEEP, BN_EPS = 1., .25, .99, 1e-3               # Keras defaults, as in the published code

def init(m, chans, samples, g):
    def glorot(shape, fan): return (torch.rand(m, *shape, generator=g) * 2 - 1) * (6 / fan) ** .5
    n = F2 * (samples // POOL1 // POOL2); G = F1 * DEPTH
    P = dict(time=glorot((F1, KERNEL), KERNEL * (1 + F1)), space=glorot((F1, DEPTH, chans), chans * (F1 + DEPTH)), time2=glorot((G, KERNEL2), KERNEL2 * (G + 1)), point=glorot((F2, G), G + F2), dense=glorot((2, n), n + 2), bias=torch.zeros(m, 2))
    for k, c in (("1", F1), ("2", G), ("3", F2)): P["scale" + k], P["shift" + k] = torch.ones(m, c), torch.zeros(m, c)
    return P, {k + s: v for s, c in (("1", F1), ("2", G), ("3", F2)) for k, v in (("mean", torch.zeros(m, c)), ("var", torch.ones(m, c)))}

def norm(x, P, S, k, train):
    """x: (batch..., m, c, t). Batch statistics while training the population model; stored ones otherwise."""
    if train:
        d = [i for i in range(x.ndim) if i not in (x.ndim - 3, x.ndim - 2)]; mu = x.mean(d); v = (x * x).mean(d) - mu ** 2
        with torch.no_grad(): S["mean" + k].lerp_(mu, 1 - BN_KEEP); S["var" + k].lerp_(v, 1 - BN_KEEP)
    else: mu, v = S["mean" + k], S["var" + k]
    r = P["scale" + k] / (v + BN_EPS).sqrt(); return x * r[..., None] + (P["shift" + k] - mu * r)[..., None]

def same(x, w):
    """'Same' convolution of x (..., n, t) with one filter per group, w (..., kernel), through the Fourier transform: same result, several times faster here."""
    K, t = w.shape[-1], x.shape[-1]; n = next_fast_len(t + K, real=True); a = K - 1 - (K - 1) // 2
    return torch.fft.irfft(torch.fft.rfft(x, n) * torch.fft.rfft(w.flip(-1), n)[..., None, :], n)[..., a:a + t]

def drop(x, p, train): return x if not train or p is None else x * (torch.rand_like(x) >= p) / (1 - p)

def time_stats(x):
    """Per trial, for x (n, chans, t): sums over sensors and samples of the padded lag vectors and their products. They give the first
    normalization's mean and variance for any time filter without filtering every sensor."""
    u = f.pad(x, ((KERNEL - 1) // 2, KERNEL // 2)).unfold(-1, KERNEL, 1); n = x.shape[1] * x.shape[2]
    return u.mean((1, 2)), torch.stack([(a := v.reshape(-1, KERNEL)).T @ a / n for v in u])

def forward(P, S, x, p=None, stats=None):
    """x: (m, b, chans, t) -> logits (m, b, 2). Pass stats (time_stats of the same trials, one set shared by all models) to train the
    population model: batch normalization and dropout on. Without stats the stored normalization is used and nothing is updated.
    Sensors are mixed before the time filters; the two linear steps commute, so the result equals the published order."""
    train = stats is not None; m, b, c, t = x.shape; w = P["time"]
    if train:
        s, q = stats[0].mean(0), stats[1].mean(0); mu = w @ s; v = ((w @ q) * w).sum(-1) - mu ** 2
        with torch.no_grad(): S["mean1"].lerp_(mu, 1 - BN_KEEP); S["var1"].lerp_(v, 1 - BN_KEEP)
    else: mu, v = S["mean1"], S["var1"]
    r = P["scale1"] / (v + BN_EPS).sqrt(); shift = (P["shift1"] - mu * r)[..., None] * P["space"].sum(-1)
    h = (P["space"].reshape(m, 1, F1 * DEPTH, c) @ x).reshape(m, b, F1, DEPTH, t)
    h = same(h.permute(0, 2, 1, 3, 4).reshape(m, F1, b * DEPTH, t), w).reshape(m, F1, b, DEPTH, t).permute(2, 0, 1, 3, 4)
    h = (h * r[..., None, None] + shift[..., None]).reshape(b, m, F1 * DEPTH, t); h = f.elu(norm(h, P, S, "2", train))
    h = f.avg_pool1d(h.reshape(b, -1, t), POOL1); h = drop(h.reshape(b, m, F1 * DEPTH, -1), p, train)
    h = same(h.permute(1, 2, 0, 3), P["time2"]).permute(2, 0, 1, 3); h = P["point"] @ h
    h = f.elu(norm(h, P, S, "3", train)); h = f.avg_pool1d(h.reshape(b, m * F2, -1), POOL2); h = drop(h.reshape(b, m, F2, -1), p, train)
    return torch.einsum("mkn,bmn->mbk", P["dense"], h.reshape(b, m, -1)) + P["bias"][:, None]

@torch.no_grad()
def constrain(P):
    for k, top in (("space", MAX_SPATIAL), ("dense", MAX_DENSE)): n = P[k].norm(dim=-1, keepdim=True); P[k] *= n.clamp(max=top) / n.clamp(min=1e-7)

def loss(L, y, w): return -(w * torch.log_softmax(L, -1).gather(-1, y[..., None])[..., 0]).sum(-1)     # (m,)
