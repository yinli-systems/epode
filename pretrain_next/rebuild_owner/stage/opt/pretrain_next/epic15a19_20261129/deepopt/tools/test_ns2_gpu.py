#!/usr/bin/env python3
"""deepopt: NorMuon17 serial step vs deepopt_ns2 two-stream step on one rank's share of C-shaped matrices (12 expert w13, 12
expert w2, 13 qg, 13 o, 12 shared w13, 12 shared w2, 1 dense w13, 1 dense w2, 13 kv): bit equality of params / buf / v
after 3 steps with fresh random grads, and time per step (AB/BA). One GPU."""
import json, sys
import torch
sys.path[:0] = ['/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner', '/opt/b300-deepopt-20261120-0830/releases/final24_v3']
import kf17_opt as KO
import deepopt_ns2 as N2
torch.manual_seed(0)
spec = [((80, 1536, 3072), 2, 12), ((80, 3072, 768), 1, 12), ((6144, 3072), 2, 13), ((3072, 3072), 1, 13), ((3072, 3072), 2, 12),
        ((3072, 1536), 1, 12), ((18432, 3072), 2, 1), ((3072, 9216), 1, 1), ((1024, 3072), 2, 13)]
def make():
    torch.manual_seed(1); ps = []
    for shp, k, n in spec:
        for _ in range(n):
            p = torch.nn.Parameter(torch.randn(shp, device='cuda') * 0.02); p.ns_split = k; ps.append(p)
    return ps
pa, pb = make(), make()
oa = KO.NorMuon17(pa, lr=4e-4, orthogonalize=KO.newton_schulz17); ob = KO.NorMuon17(pb, lr=4e-4, orthogonalize=KO.newton_schulz17)
N2.install(ob)
for it in range(3):
    torch.manual_seed(100 + it)
    for x, y in zip(pa, pb):
        gr = torch.randn(x.shape, device='cuda') * 1e-3; x.grad = gr.clone(); y.grad = gr.clone()
    oa.step(clip=0.9); ob.step(clip=0.9); torch.cuda.synchronize()
same_p = all(torch.equal(x, y) for x, y in zip(pa, pb))
same_s = all(torch.equal(oa.state[x]['buf'], ob.state[y]['buf']) and torch.equal(oa.state[x]['v'], ob.state[y]['v']) for x, y in zip(pa, pb))
def tm(o, n=4):
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); o.step(clip=1.0); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    ts.sort(); return ts[len(ts) // 2]
t = dict(serial=[], two_stream=[])
for r in range(4):
    for nm, o in ([('serial', oa), ('two_stream', ob)] if r % 2 == 0 else [('two_stream', ob), ('serial', oa)]):
        t[nm].append(round(tm(o), 2))
print(json.dumps(dict(params_bit_identical=same_p, state_bit_identical=same_s, n_params=len(pa), step_ms=t), indent=1))
