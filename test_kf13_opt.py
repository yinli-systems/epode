#!/usr/bin/env python3
import torch
from kf13_opt import NorMuon


def ns(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float(); tr = X.size(-2) > X.size(-1)
    X = X.mT if tr else X
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT; X = a * X + (b * A + c * A @ A) @ X
    return X.mT if tr else X


torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(3, 16, 8) * .1); F = torch.nn.Parameter(torch.randn(32, 8) * .1); F.ns_split = 2
T, T2 = torch.randn(3, 16, 8) * .1, torch.randn(32, 8) * .1
o = NorMuon([W, F], lr=.02, wd=0., orthogonalize=ns)
l0 = None
for i in range(300):
    o.zero_grad(); l = (W - T).pow(2).mean() + (F - T2).pow(2).mean(); l.backward(); l0 = l0 or l.item(); o.step()
assert l.item() < l0 * .05, (l0, l.item())
p = torch.nn.Parameter(torch.ones(8, 8)); p.grad = torch.randn(8, 8); before = p.detach().clone()
o2 = NorMuon([p], lr=.01, wd=.5, orthogonalize=ns); o2.step()
step = (p.detach() - before)
assert 0.002 < step.pow(2).mean().sqrt() < 0.01, step.pow(2).mean().sqrt()
sd = o.state_dict()
o3 = NorMuon([W, F], lr=.02, wd=0., orthogonalize=ns); o3.load_state_dict(sd)
o3.zero_grad(); ((W - T).pow(2).mean() + (F - T2).pow(2).mean()).backward(); o3.step()
assert o3.state[W]['buf'].dtype == torch.bfloat16 and o3.state[W]['v'].dtype == torch.float32
print('PASS normuon loss', round(l0, 4), '->', round(l.item(), 5), 'state rows', o.state[F]['v'].shape)
