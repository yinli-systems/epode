#!/usr/bin/env python3
"""deepopt: FA4 (flash_attn.cute) forward+backward cost for C's attention (Q24 / KV4 / D128, window 1024 local, causal global),
with the real document boundaries of the first step of the training stream (bench reels real=1, seed 20261106; one rank's
packets: ten micro-12 + one micro-8), and the backward knobs that the installed FA4 reads per call:
  FLASH_ATTENTION_BWD_PACK_GQA = auto | 0 | 1          FLASH_ATTENTION_BWD_TILE_N = (unset) | 64
(FA_DISABLE_2CTA is read at import: pass it in the process env; the tag says which.)
Per variant: the complete per-rank window = 26 layers x 11 packets (19 local + 7 global layers per packet), CUDA events,
AB/BA alternation over 4 rounds; numerics: dq/dk/dv/out of each variant vs the default (rel. max diff; FA4 bwd is
non-deterministic by default, so the default is also compared with itself).
usage: bench_fa4_bwd.py TAG"""
import json, os, sys, time
import numpy as np
import torch
sys.path[:0] = ['/opt/pretrain_next/epic_validation_20261129', '/opt/b300-deepopt-20261120-0830/releases/final24_v3']
from fast_reels import SkipMixedReels as MixedReels
from flash_attn.cute import flash_attn_varlen_func

tag = sys.argv[1] if len(sys.argv) > 1 else 'default'
EOT, T, H, HK, DH = 0, 4096, 24, 4, 128
reels = MixedReels('/opt/pretrain_next/bench/reels', 'real=1', T, 20261106)
sched = [12] * 20 + [8] * 2
packets = []
for i, m in enumerate(sched):
    rr = reels.next(m)
    if i % 2:                    # rank 0's packets: micros 0, 2, ..., 20
        continue
    rows = rr[:, :-1].numpy()
    b, t = rows.shape; bnd = []
    for r in range(b):
        e = np.flatnonzero(rows[r] == EOT)
        e = e[np.concatenate(([True], e[1:] != e[:-1] + 1))] if len(e) else e
        st = np.unique(np.concatenate(([0], e))); bnd.extend((r * t + st).tolist())
    bnd.append(b * t)
    off = np.asarray(bnd, dtype=np.int32)
    packets.append((b * t, torch.from_numpy(off).cuda(), int(np.diff(off).max())))
gen = torch.Generator(device='cuda').manual_seed(5)
bufs = {}
for n in sorted({p[0] for p in packets}):
    q = torch.randn(n, H, DH, device='cuda', dtype=torch.bfloat16, generator=gen)
    k = torch.randn(n, HK, DH, device='cuda', dtype=torch.bfloat16, generator=gen)
    v = torch.randn(n, HK, DH, device='cuda', dtype=torch.bfloat16, generator=gen)
    g = torch.randn(n, H, DH, device='cuda', dtype=torch.bfloat16, generator=gen) * 0.01
    bufs[n] = (q, k, v, g)
LAYERS = [(1023, 0) if (l % 4 != 3 and l != 25) else (None, None) for l in range(26)]


def call(n, cu, mx, win, need):
    q, k, v, g = bufs[n]
    q, k, v = (t.detach().requires_grad_() for t in (q, k, v))
    o = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=mx, max_seqlen_k=mx, causal=True, window_size=win)
    o = o[0] if isinstance(o, tuple) else o
    o.backward(g)
    return (o.detach(), q.grad, k.grad, v.grad) if need else None


VARIANTS = [('auto', {}), ('packgqa0', {'FLASH_ATTENTION_BWD_PACK_GQA': '0'}), ('packgqa1', {'FLASH_ATTENTION_BWD_PACK_GQA': '1'}),
            ('tilen64', {'FLASH_ATTENTION_BWD_TILE_N': '64'})]


def setenv(d):
    for kk in ('FLASH_ATTENTION_BWD_PACK_GQA', 'FLASH_ATTENTION_BWD_TILE_N'):
        os.environ.pop(kk, None)
    os.environ.update(d)


def window():
    for n, cu, mx in packets:
        for win in LAYERS:
            call(n, cu, mx, win, False)


ok, ref, out = {}, {}, {}
for name, env in VARIANTS:
    setenv(env)
    try:
        n, cu, mx = packets[0]
        res = [call(n, cu, mx, (1023, 0), True), call(n, cu, mx, (None, None), True)]
        if name == 'auto':
            ref = res
            res2 = [call(n, cu, mx, (1023, 0), True), call(n, cu, mx, (None, None), True)]
            out['auto_vs_auto'] = [[float((a.float() - b.float()).abs().max() / b.float().abs().max()) for a, b in zip(r1, r0)] for r1, r0 in zip(res2, ref)]
        else:
            out[f'{name}_vs_auto'] = [[float((a.float() - b.float()).abs().max() / b.float().abs().max()) for a, b in zip(r1, r0)] for r1, r0 in zip(res, ref)]
        window(); torch.cuda.synchronize(); ok[name] = env
    except Exception as e:
        out[f'{name}_error'] = f'{type(e).__name__}: {e}'[:300]
times = {k: [] for k in ok}
names = list(ok)
for rnd in range(4):
    for name in (names if rnd % 2 == 0 else names[::-1]):
        setenv(ok[name])
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(); a.record(); window(); b.record(); torch.cuda.synchronize()
        times[name].append(a.elapsed_time(b))
out['window_ms'] = {k: dict(median=round(float(np.median(v)), 1), all=[round(x, 1) for x in v]) for k, v in times.items()}
out['tag'] = tag; out['FA_DISABLE_2CTA'] = os.environ.get('FA_DISABLE_2CTA', '0'); out['FA_CLC'] = os.environ.get('FA_CLC', '0')
out['packets'] = [(n, int(cu.numel() - 1), mx) for n, cu, mx in packets]
print(json.dumps(out), flush=True)
