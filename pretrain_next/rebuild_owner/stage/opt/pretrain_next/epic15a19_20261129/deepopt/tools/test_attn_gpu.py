#!/usr/bin/env python3
"""deepopt: deepopt_attn.fused_post_proj_attn vs the training reference (the frozen QK-fused attention body), on a 3-layer
chain (layer 0 makes v1, layers 1 and 2 mix it with lam), real document boundaries (one micro-12 packet of the training
stream). Reference A = the chain under torch.compile (what training runs), B = eager. Reports, for every output and input
gradient, max abs / rel-to-max diff and #differing elements for fused-vs-A and B-vs-A (the natural spread), and the
extreme_tp version (copied) vs A for comparison. Timing: one layer fwd+bwd, compiled reference vs fused, AB/BA.
One GPU."""
import json, sys
import numpy as np
import torch
sys.path[:0] = ['/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner', '/opt/pretrain_next/epic15a19_20261129/deepopt/extreme_copy/code',
                '/opt/pretrain_next/epic_validation_20261129', '/opt/b300-deepopt-20261120-0830/releases/final24_v3']
import qk_norm_rope as QK
import keyframe_extreme_backend as KEB
import deepopt_attn as DA
from fast_reels import SkipMixedReels as MixedReels

torch.manual_seed(7)
B, T, HQ, HK, HD = 12, 4096, 24, 4, 128
N, Dq, Dkv = B * T, HQ * HD, HK * HD
eps = 1.1920928955078125e-07
rr = MixedReels('/opt/pretrain_next/bench/reels', 'real=1', T, 20261106).next(B)
rows = rr[:, :-1].numpy(); bnd = []
for i in range(B):
    e = np.flatnonzero(rows[i] == 0); e = e[np.concatenate(([True], e[1:] != e[:-1] + 1))] if len(e) else e
    bnd.extend((i * T + np.unique(np.concatenate(([0], e)))).tolist())
bnd.append(B * T); off = torch.tensor(bnd, dtype=torch.int32, device='cuda'); mx = int(np.diff(np.asarray(bnd)).max())
mask = KEB.VarlenMask(off, mx, 1024)
th = 1.0 / (1e5 ** (torch.arange(0, HD, 2, device='cuda').float() / HD)); fr = torch.outer(torch.arange(T, device='cuda').float(), th)
cos, sin = fr.cos(), fr.sin()

L = 3
P = dict(qg=[torch.randn(B, T, 2 * Dq, device='cuda').bfloat16() for _ in range(L)],
         kv=[torch.randn(B, T, 2 * Dkv, device='cuda').bfloat16() for _ in range(L)],
         qn=[(torch.rand(HD, device='cuda') + .5) for _ in range(L)], kn=[(torch.rand(HD, device='cuda') + .5) for _ in range(L)],
         lam=[None, torch.tensor(0.5, device='cuda'), torch.tensor(0.3, device='cuda')])
G = [torch.randn(B, T, Dq, device='cuda').bfloat16() * 1e-2 for _ in range(L)]


def ref_layer(qg, kv, qn, kn, lam, v1):
    q, gate = qg.split(Dq, -1)
    key, value = kv.split(Dkv, -1)
    q, key = QK.qk_norm_rope(q.view(B, T, HQ, HD), key.view(B, T, HK, HD), qn, kn, cos, sin, eps, False, False)
    value = value.view(B, T, HK, HD)
    if v1 is None:
        v1 = value
    else:
        value = torch.lerp(value.float(), v1.float(), lam)
    out = KEB.run_fa4(q.reshape(-1, HQ, HD), key.reshape(-1, HK, HD), value.bfloat16().reshape(-1, HK, HD), mask)
    return out.reshape(B, T, -1) * torch.sigmoid(gate), v1


cref_layer = torch.compile(ref_layer, dynamic=False)


def fused_layer(qg, kv, qn, kn, lam, v1):
    return DA.fused_post_proj_attn(qg, kv, qn, kn, cos, sin, v1, lam, mask, eps, HQ, HK, HD, KEB.run_fa4)


def chain(layer):
    leaves = {k: [None if t is None else t.detach().clone().requires_grad_() for t in v] for k, v in P.items()}
    v1, ys = None, []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for l in range(L):
            y, v1 = layer(leaves['qg'][l], leaves['kv'][l], leaves['qn'][l], leaves['kn'][l], leaves['lam'][l], v1)
            ys.append(y)
    torch.autograd.backward(ys, G)
    grads = {f'{k}{l}': leaves[k][l].grad for k in leaves for l in range(L) if leaves[k][l] is not None}
    return {f'y{l}': ys[l].detach() for l in range(L)}, grads


def st(a, b):
    a, b = a.float(), b.float(); d = (a - b).abs()
    return dict(max_abs=float(d.max()), rel_to_max=float(d.max() / b.abs().max().clamp_min(1e-30)), n_diff=int((d > 0).sum()), n=a.numel())


yA, gA = chain(cref_layer); yB, gB = chain(ref_layer); yF, gF = chain(fused_layer)
res = dict(fused_vs_compiled={k: st(v, yA[k]) for k, v in yF.items()}, eager_vs_compiled={k: st(v, yA[k]) for k, v in yB.items()})
res['fused_vs_compiled'].update({k: st(v, gA[k]) for k, v in gF.items()})
res['eager_vs_compiled'].update({k: st(v, gA[k]) for k, v in gB.items()})
try:
    import extreme_ops as EO, deepopt_qk as DQK
    def ext_layer(qg, kv, qn, kn, lam, v1):
        return EO._FusedPostProjAttn.apply(qg, kv, qn, kn, cos, sin, v1, lam, mask, eps, HQ, HK, HD, DQK, KEB.run_fa4)
    yE, gE = chain(ext_layer)
    res['extreme_vs_compiled'] = {k: st(v, yA[k]) for k, v in yE.items()}
    res['extreme_vs_compiled'].update({k: st(v, gA[k]) for k, v in gE.items()})
except Exception as e:
    res['extreme_error'] = f'{type(e).__name__}: {e}'[:300]


def t_layer(layer, n=12):
    qg = P['qg'][1].detach().requires_grad_(); kv = P['kv'][1].detach().requires_grad_()
    v1 = P['kv'][0][..., Dkv:].reshape(B, T, HK, HD).detach().requires_grad_()
    ts = []
    for i in range(n + 3):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y, _ = layer(qg, kv, P['qn'][1], P['kn'][1], P['lam'][1].detach().requires_grad_(), v1)
        y.backward(G[1]); b.record(); torch.cuda.synchronize()
        if i >= 3: ts.append(a.elapsed_time(b))
    ts.sort(); return round(ts[len(ts) // 2], 3)


tm = dict(compiled_ref=[], fused=[])
for r in range(4):
    for nm, fn in ([('compiled_ref', cref_layer), ('fused', fused_layer)] if r % 2 == 0 else [('fused', fused_layer), ('compiled_ref', cref_layer)]):
        tm[nm].append(t_layer(fn))
res['timing_ms_1layer_fwd_bwd_incl_FA4'] = {k: dict(median=float(np.median(v)), all=v) for k, v in tm.items()}
print(json.dumps(res, indent=1))
