#!/usr/bin/env python3
"""FA4 (flash_attn.cute) fwd+bwd error against an FP64 reference, C's attention (Q24/KV4/D128, causal, window 1024 local and
causal global), varlen with document boundaries, several seeds. FA_DISABLE_2CTA is read at import: run once per value and
compare the printed JSON. Reports per tensor (out, dq, dk, dv) max and mean |err| / rms(ref)."""
import json, os, sys, math, torch
from flash_attn.cute import flash_attn_varlen_func
H, HK, D = 24, 4, 128
out = dict(FA_DISABLE_2CTA=os.environ.get('FA_DISABLE_2CTA', '0'), cases={})
def ref(q, k, v, cu, win):
    o = torch.zeros_like(q, dtype=torch.float64)
    for s, e in zip(cu[:-1].tolist(), cu[1:].tolist()):
        n = e - s; qs = q[s:e].double(); ks = k[s:e].double().repeat_interleave(H // HK, 1); vs = v[s:e].double().repeat_interleave(H // HK, 1)
        sc = torch.einsum('qhd,khd->hqk', qs, ks) / math.sqrt(D)
        i = torch.arange(n, device=q.device)
        m = i[None, :] <= i[:, None]
        if win is not None: m &= i[None, :] >= i[:, None] - win
        sc = sc.masked_fill(~m[None], float('-inf'))
        o[s:e] = torch.einsum('hqk,khd->qhd', sc.softmax(-1), vs)
    return o
for seed in range(int(os.environ.get('NSEED', '8'))):
    g = torch.Generator(device='cuda').manual_seed(100 + seed)
    lens = [2048, 1500, 3000, 640, 1004]; cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device='cuda', dtype=torch.int32); N = int(cu[-1])
    q = torch.randn(N, H, D, device='cuda', generator=g).bfloat16(); k = torch.randn(N, HK, D, device='cuda', generator=g).bfloat16()
    v = torch.randn(N, HK, D, device='cuda', generator=g).bfloat16(); go = (torch.randn(N, H, D, device='cuda', generator=g) * .01).bfloat16()
    for wname, win in (('local1023', 1023), ('global', None)):
        qq, kk, vv = (t.clone().requires_grad_() for t in (q, k, v))
        o = flash_attn_varlen_func(qq, kk, vv, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max(lens), max_seqlen_k=max(lens), causal=True,
                                   window_size=(win, 0) if win is not None else (None, None))
        o = o[0] if isinstance(o, tuple) else o
        o.backward(go)
        q64, k64, v64 = (t.double().requires_grad_() for t in (q, k, v))
        o64 = ref(q64, k64, v64, cu, win); o64.backward(go.double())
        r = {}
        for name, a, b in (('out', o, o64), ('dq', qq.grad, q64.grad), ('dk', kk.grad, k64.grad), ('dv', vv.grad, v64.grad)):
            e = (a.double() - b).abs(); rms = float(b.pow(2).mean().sqrt())
            r[name] = dict(max=float(e.max()) / rms, mean=float(e.mean()) / rms)
        out['cases'][f'seed{seed}_{wname}'] = r
print(json.dumps(out))
