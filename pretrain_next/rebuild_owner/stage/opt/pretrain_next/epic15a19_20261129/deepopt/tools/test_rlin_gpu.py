#!/usr/bin/env python3
"""deepopt: _RouterLinear (backward reuses bf16(h32)) vs the original router line, both under torch.compile inside an outer
BF16 autocast, as in the MoE region: scores = sigmoid(linear(h32, router)) -> loss with random upstream weights. Bit
equality of scores, d(h32), d(router); timing fwd+bwd. One GPU."""
import json, sys, os
os.environ['DEEPOPT_RLIN'] = '1'
import torch
sys.path.insert(0, '/opt/pretrain_next/epic15a19_20261129/deepopt/staging')
import deepopt_fork as F

torch.manual_seed(0)
N, D, E = 49152, 3072, 80
h32 = torch.randn(N, D, device='cuda')
hb = h32.to(torch.bfloat16)
router = (torch.randn(E, D, device='cuda') * 0.02)
g = torch.randn(N, E, device='cuda')


def ref(h, r, hb):
    with torch.autocast('cuda', enabled=False):
        return torch.sigmoid(torch.nn.functional.linear(h, r.float()))


def new(h, r, hb):
    with torch.autocast('cuda', enabled=False):
        return torch.sigmoid(F._RouterLinear.apply(h, r, hb))


def run(fn):
    h = h32.clone().requires_grad_(); r = router.clone().requires_grad_()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        s = fn(h, r, hb)
    (s * g).sum().backward()
    return s.detach(), h.grad, r.grad


cr, cn = torch.compile(ref, dynamic=False), torch.compile(new, dynamic=False)
a, b = run(cr), run(cn)
res = {nm: dict(bit_identical=bool(torch.equal(x, y)), max_abs=float((x - y).abs().max())) for nm, x, y in zip(('scores', 'd_h32', 'd_router'), a, b)}
print(json.dumps(res, indent=1))
