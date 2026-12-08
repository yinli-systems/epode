#!/usr/bin/env python3
"""deepopt: launch configs (rows per program BM, num_warps) of the frozen fused QK RMSNorm+RoPE kernels (qk_norm_rope._forward /
_backward), C shapes: micro 12, q (12,4096,24,128) and k (12,4096,4,128) as strided views of the qg / kv projection outputs.
Rows are independent, so outputs dq/dk/oq/ok must be bit-identical for every config (checked); only the dW partial grouping
changes (FP32 summation order). Median us, AB/BA over configs. One GPU."""
import json, sys, itertools
import torch, triton
sys.path[:0] = ['/opt/b300-deepopt-20261120-0830/releases/final24_v3']
import qk_norm_rope as QK

B, T, HQ, HK, D = 12, 4096, 24, 4, 128
g = torch.Generator(device='cuda').manual_seed(3)
qg = torch.randn(B, T, 2 * HQ * D, device='cuda', dtype=torch.bfloat16, generator=g)
kv = torch.randn(B, T, 2 * HK * D, device='cuda', dtype=torch.bfloat16, generator=g)
q = qg[..., :HQ * D].view(B, T, HQ, D); k = kv[..., :HK * D].view(B, T, HK, D)
qw = torch.rand(D, device='cuda') + .5; kw = torch.rand(D, device='cuda') + .5
th = 1.0 / (1e5 ** (torch.arange(0, D, 2, device='cuda').float() / D)); f = torch.outer(torch.arange(T, device='cuda').float(), th)
cos, sin = f.cos(), f.sin()
gq = torch.randn(B, T, HQ, D, device='cuda', dtype=torch.bfloat16, generator=g) * 1e-3
gk = torch.randn(B, T, HK, D, device='cuda', dtype=torch.bfloat16, generator=g) * 1e-3
nq, nk = B * T * HQ, B * T * HK
eps = 1.1920928955078125e-07


def fwd(bm, nw):
    oq = torch.empty(q.shape, device='cuda', dtype=q.dtype); ok = torch.empty(k.shape, device='cuda', dtype=k.dtype)
    rq = torch.empty(nq, device='cuda'); rk = torch.empty(nk, device='cuda')
    QK._forward[(triton.cdiv(nq, bm) + triton.cdiv(nk, bm),)](q, k, qw, kw, cos, sin, oq, ok, rq, rk, nq, nk, HQ, HK, T, q.stride(1), k.stride(1), D, bm, eps, False, num_warps=nw)
    return oq, ok, rq, rk


def bwd(bm, nw, rq, rk):
    dq = torch.empty(q.shape, device='cuda', dtype=q.dtype); dk = torch.empty(k.shape, device='cuda', dtype=k.dtype)
    pq = torch.empty((triton.cdiv(nq, bm), D), device='cuda'); pk = torch.empty((triton.cdiv(nk, bm), D), device='cuda')
    QK._backward[(pq.shape[0] + pk.shape[0],)](q, k, qw, kw, cos, sin, rq, rk, gq, gk, dq, dk, pq, pk, nq, nk, HQ, HK, T, q.stride(1), k.stride(1), D, bm, False, num_warps=nw)
    return dq, dk, QK._reduce_dw(pq, qw), QK._reduce_dw(pk, kw)


def tm(fn, n=20):
    for _ in range(3): fn()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    ts.sort(); return ts[len(ts) // 2]


cfgs = [(bm, nw) for bm, nw in itertools.product((16, 32, 64), (4, 8))]
ref_f = fwd(16, 4); ref_b = bwd(16, 4, ref_f[2], ref_f[3])
out = {}
for rnd in range(2):
    for bm, nw in (cfgs if rnd == 0 else cfgs[::-1]):
        kk = f'bm{bm}_w{nw}'
        ff = fwd(bm, nw); bb = bwd(bm, nw, ff[2], ff[3])
        same = all(torch.equal(a, b) for a, b in zip(ff, ref_f)) and torch.equal(bb[0], ref_b[0]) and torch.equal(bb[1], ref_b[1])
        dwd = max(float((bb[2] - ref_b[2]).abs().max() / ref_b[2].abs().max()), float((bb[3] - ref_b[3]).abs().max() / ref_b[3].abs().max()))
        tf = tm(lambda: fwd(bm, nw)); tb = tm(lambda: bwd(bm, nw, ff[2], ff[3]))
        o = out.setdefault(kk, dict(fwd_us=[], bwd_us=[], outputs_bit_identical=same, dw_rel_diff=dwd))
        o['fwd_us'].append(round(tf, 1)); o['bwd_us'].append(round(tb, 1))
print(json.dumps(out, indent=1))
