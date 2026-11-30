#!/usr/bin/env python3
"""V5 step 1: antigravity's v4 pointwise kernels vs the kernels v3 actually runs, at the v3 micro-14 shapes, one GPU.
Each pair: bit-exact outputs (torch.equal on the raw bits) + median CUDA-event time (AB/BA alternated). A v4 kernel is a
port candidate only if bit-exact AND faster. usage: bench_v4_kernels.py OUT.json"""
import json, sys, torch, triton
sys.path.insert(0, '/opt/pretrain_next/extreme_tp_20261129/code')
import extreme_v2 as EV2, extreme_v4 as EV4, moe_fp8 as M, swiglu14 as SW
dev = 'cuda'; torch.manual_seed(3)
def tm(fn, n=20):
    for _ in range(3): fn()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    ts.sort(); return round(ts[n // 2], 1)
def ab(f_old, f_new, rounds=4):
    o, n = [], []
    for r in range(rounds):
        if r % 2 == 0: o.append(tm(f_old)); n.append(tm(f_new))
        else: n.append(tm(f_new)); o.append(tm(f_old))
    o.sort(); n.sort(); return o[rounds // 2], n[rounds // 2]
res = {}
def rec(name, exact, t_old, t_new):
    res[name] = dict(bit_exact=bool(exact), us_v3=t_old, us_v4=t_new, speedup=round(t_old / t_new, 3))
    print(json.dumps({name: res[name]}), flush=True)
# 1. SwiGLU (shared expert F=1536, dense F=9216), M = 14 * 4096 rows, no gate (HAS_W=False)
Mrows = 14 * 4096
for F in (1536, 9216):
    h = (torch.randn(Mrows, 2 * F, device=dev) * 2).bfloat16(); g = (torch.randn(Mrows, F, device=dev) * .1).bfloat16()
    BF = 512 if F == 1536 else 1024
    def v4f():
        y = torch.empty(Mrows, F, device=dev, dtype=torch.bfloat16)
        EV4._swiglu_2d_fwd[(triton.cdiv(Mrows, 4), F // BF)](h, y, Mrows, F=F, BM=4, BF=BF, num_warps=4); return y
    def v4b():
        dh = torch.empty_like(h)
        EV4._swiglu_2d_bwd[(triton.cdiv(Mrows, 4), F // BF)](h, g, dh, Mrows, F=F, BM=4, BF=BF, num_warps=4); return dh
    rec(f'swiglu_fwd_F{F}', torch.equal(SW.swiglu(h).view(torch.int16), v4f().view(torch.int16)), *ab(lambda: SW.swiglu(h), v4f))
    rec(f'swiglu_bwd_F{F}', torch.equal(SW.swiglu_bwd(h, g).view(torch.int16), v4b().view(torch.int16)), *ab(lambda: SW.swiglu_bwd(h, g), v4b))
    del h, g
# 2. gather_bf16 (expert rows), N = 14*4096 tokens, k = 2, Mp = N*k + 128*80
N = 14 * 4096; k = 2; E = 80; Mp = N * k + 128 * E
x = torch.randn(N, 3072, device=dev).bfloat16()
src = torch.full((Mp,), N, device=dev, dtype=torch.int64); perm = torch.randperm(N * k, device=dev)
src[perm[: N * k]] = torch.arange(N * k, device=dev) // k
def v4g():
    xp = torch.empty(Mp, 3072, device=dev, dtype=torch.bfloat16)
    EV4._gather_bf16_3x1024[(triton.cdiv(Mp, 4),)](x, src, xp, N, Mp, BR=4, num_warps=8); return xp
rec('gather_bf16', torch.equal(M.gather_bf16(x, src).view(torch.int16), v4g().view(torch.int16)), *ab(lambda: M.gather_bf16(x, src), v4g))
# 3. combine rows (FUSE_ADD2 and plain): o (Mp, 3072) bf16, inv (N*k,)
o = torch.randn(Mp, 3072, device=dev).bfloat16(); inv = perm[: N * k].contiguous()
sh = torch.randn(N, 3072, device=dev).bfloat16(); xm = torch.randn(N, 3072, device=dev).bfloat16()
for fuse in (True, False):
    def v3c():
        y = torch.empty(N, 3072, device=dev, dtype=torch.bfloat16)
        EV2._combine_rows_wide[(triton.cdiv(N, 4 if fuse else 8), 3072 // 512)](o, inv, sh if fuse else y, xm if fuse else y, y, N, 3072, k,
                                R=4 if fuse else 8, BD=512, FUSE_ADD2=fuse, num_warps=8); return y
    def v4c():
        y = torch.empty(N, 3072, device=dev, dtype=torch.bfloat16)
        EV4._combine_rows_3x1024[(triton.cdiv(N, 4),)](o, inv, sh if fuse else y, xm if fuse else y, y, N, K=k, R=4, FUSE_ADD2=fuse, num_warps=8); return y
    rec(f'combine_rows_fuse{int(fuse)}', torch.equal(v3c().view(torch.int16), v4c().view(torch.int16)), *ab(v3c, v4c))
json.dump(res, open(sys.argv[1], 'w'), indent=1)
