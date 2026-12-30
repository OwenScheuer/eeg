"""Synthetic data only."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np, pytest, torch
import eegnet as en

def textbook(P, S, i, x, train):
    """The published layer order, built from standard PyTorch layers with model i's weights."""
    nn = torch.nn; bn = lambda c, k: nn.BatchNorm2d(c, eps=en.BN_EPS, momentum=1 - en.BN_KEEP); C, T = x.shape[1:]
    L = [nn.ZeroPad2d((39, 40, 0, 0)), nn.Conv2d(1, 8, (1, 80), bias=False), bn(8, "1"), nn.Conv2d(8, 16, (C, 1), groups=8, bias=False), bn(16, "2"), nn.ELU(), nn.AvgPool2d((1, 5)),
         nn.ZeroPad2d((9, 10, 0, 0)), nn.Conv2d(16, 16, (1, 20), groups=16, bias=False), nn.Conv2d(16, 16, 1, bias=False), bn(16, "3"), nn.ELU(), nn.AvgPool2d((1, 10)), nn.Flatten(), nn.Linear(96, 2)]
    M = nn.Sequential(*L).double()
    with torch.no_grad():
        for l, k in ((1, "time"), (3, "space"), (8, "time2"), (9, "point")): L[l].weight.copy_(P[k][i].reshape(L[l].weight.shape))
        L[14].weight.copy_(P["dense"][i]); L[14].bias.copy_(P["bias"][i])
        for l, k in ((2, "1"), (4, "2"), (10, "3")): L[l].weight.copy_(P["scale" + k][i]); L[l].bias.copy_(P["shift" + k][i]); L[l].running_mean.copy_(S["mean" + k][i]); L[l].running_var.copy_(S["var" + k][i])
    M.train(train); return M, M(x[:, None])
def setup(m=3, b=40, seed=0):
    g = torch.Generator().manual_seed(seed); P, S = en.init(m, 8, 320, g); P = {k: (v + .1 * torch.randn(v.shape, generator=g)).double() for k, v in P.items()}; S = {k: (v + .2 * torch.rand(v.shape, generator=g)).double() for k, v in S.items()}
    return P, S, torch.randn(b, 8, 320, generator=g).double() + .3

@pytest.mark.parametrize("b", [10, 40])
def test_matches_the_published_layers_when_frozen(b):
    P, S, x = setup(b=b); out = en.forward(P, S, x[None].expand(3, -1, -1, -1))
    for i in range(3): assert torch.allclose(out[i], textbook(P, S, i, x, False)[1], atol=1e-9)
@pytest.mark.parametrize("b", [10, 40])
def test_matches_the_published_layers_in_training(b):
    P, S, x = setup(b=b); S0 = {k: v.clone() for k, v in S.items()}; Q = {k: v.clone().requires_grad_() for k, v in P.items()}; out = en.forward(Q, S, x[None].expand(3, -1, -1, -1), stats=en.time_stats(x)); (out ** 2).sum().backward()
    for i in range(3):
        M, o = textbook(P, S0, i, x, True); assert torch.allclose(out[i], o, atol=1e-9); (o ** 2).sum().backward()
        for l, k in ((1, "time"), (3, "space"), (8, "time2"), (9, "point"), (14, "dense")): assert torch.allclose(Q[k].grad[i], M[l].weight.grad.reshape(Q[k][i].shape), atol=1e-7), k
        for l, k in ((2, "1"), (4, "2"), (10, "3")):
            assert torch.allclose(S["mean" + k][i], M[l].running_mean, atol=1e-9); n = {"1": b * 8 * 320, "2": b * 320, "3": b * 64}[k]   # PyTorch stores the unbiased variance
            assert torch.allclose(S["var" + k][i], S0["var" + k][i] * .99 + (M[l].running_var - S0["var" + k][i] * .99) * (n - 1) / n, atol=1e-9)
def test_a_trials_answer_does_not_depend_on_the_other_trials():
    P, S, x = setup(); s = {k: v.clone() for k, v in S.items()}; a = en.forward(P, S, x[None].expand(3, -1, -1, -1)); y = x.clone(); y[5:] *= 7; b = en.forward(P, S, y[None].expand(3, -1, -1, -1)); assert torch.allclose(a[:, :5], b[:, :5], atol=1e-10)
    assert all(torch.equal(s[k], S[k]) for k in S)
def test_weight_limits():
    P, _, _ = setup(); P = {k: v * 50 for k, v in P.items()}; en.constrain(P); assert P["space"].norm(dim=-1).max() <= 1 + 1e-9 and P["dense"].norm(dim=-1).max() <= .25 + 1e-9
