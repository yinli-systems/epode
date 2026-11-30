import torch, triton, triton.language as tl
from triton.language.extra.cuda import libdevice
import deepopt_fork as DF
import extreme_v2 as EV2
import extreme_v4 as EV4

def bench(fn, w=8, r=25):
    for _ in range(w): fn()
    torch.cuda.synchronize()
    s = [torch.cuda.Event(enable_timing=True) for _ in range(r)]
    e = [torch.cuda.Event(enable_timing=True) for _ in range(r)]
    for i in range(r): s[i].record(); fn(); e[i].record()
    torch.cuda.synchronize()
    return round(sorted(s[i].elapsed_time(e[i]) for i in range(r))[r//2], 4)

@triton.jit
def _addfork_rlin_fused(X, A, W, ROUTER, XM, HE, RSTD, LOGITS, M, eps, E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mok = rm < M
    r64 = rm.to(tl.int64)[:, None] * 3072
    sq = tl.zeros((BM,), dtype=tl.float32)
    for k0 in range(0, 3072, 256):
        rk = k0 + tl.arange(0, 256)[None, :]
        xv = tl.load(X + r64 + rk, mask=mok[:, None], other=0.).to(tl.float32)
        av = tl.load(A + r64 + rk, mask=mok[:, None], other=0.).to(tl.float32)
        xmv = (xv + av).to(tl.bfloat16)
        tl.store(XM + r64 + rk, xmv, mask=mok[:, None])
        xmf = xmv.to(tl.float32)
        sq += tl.sum(xmf * xmf, axis=1)
    rstd = libdevice.rsqrt(sq * (1.0 / 3072.0) + eps)
    tl.store(RSTD + rm, rstd, mask=mok)
    rn = tl.arange(0, BN)
    nok = rn < E
    rn64 = rn.to(tl.int64)[None, :] * 3072
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, 3072, BK):
        rk = k0 + tl.arange(0, BK)
        xmf = tl.load(XM + r64 + rk[None, :], mask=mok[:, None], other=0.).to(tl.float32)
        wv = tl.load(W + rk).to(tl.float32)[None, :]
        ht = (xmf * rstd[:, None]) * wv
        tl.store(HE + r64 + rk[None, :], ht.to(tl.bfloat16), mask=mok[:, None])
        rt = tl.load(ROUTER + rn64 + rk[:, None], mask=nok[None, :], other=0.).to(tl.float32)
        acc += tl.dot(ht, rt, input_precision='tf32')
    tl.store(LOGITS + rm.to(tl.int64)[:, None] * E + rn[None, :], acc, mask=mok[:, None] & nok[None, :])

M = 65536; D = 3072; E = 80
x = torch.randn(M, D, device='cuda', dtype=torch.bfloat16)
a = torch.randn(M, D, device='cuda', dtype=torch.bfloat16)
w = torch.randn(D, device='cuda', dtype=torch.float32)
rt = torch.randn(E, D, device='cuda', dtype=torch.float32)
xm = torch.empty_like(x); he = torch.empty_like(x); rstd = torch.empty(M, device='cuda', dtype=torch.float32); lg = torch.empty(M, E, device='cuda', dtype=torch.float32)

t_v3_af = bench(lambda: EV2.addfork3_rlin(x, a, w, rt))
for bm in (64, 128):
    for bk in (64, 128):
        for nw in (4, 8):
            t_f = bench(lambda bm=bm, bk=bk, nw=nw: _addfork_rlin_fused[(triton.cdiv(M, bm),)](x, a, w, rt, xm, he, rstd, lg, M, 1.1920929e-7, E=80, BM=bm, BN=128, BK=bk, num_warps=nw, num_stages=2))
            print(f'addfork3_rlin fwd: V3={t_v3_af} ms | 1kernel(BM={bm},BK={bk},w={nw})={t_f} ms ({t_v3_af/t_f:.2f}x)')

t_f2_v3 = bench(lambda: DF._launch_fwd(x, None, w, 2, False))
for br in (2, 4):
    for nw in (4, 8):
        t_f2_v4 = bench(lambda br=br, nw=nw: EV4._fork_fwd_nbf1_3x1024[(triton.cdiv(M, br),)](x, x, w, x, he, rstd, M, 1.1920929e-7, HAS_A=False, BR=br, num_warps=nw, num_stages=2))
        print(f'fork2 fwd: V3={t_f2_v3} ms | V4_nbf1(BR={br},w={nw})={t_f2_v4} ms ({t_f2_v3/t_f2_v4:.2f}x)')

g1 = torch.randn_like(x); g2 = torch.randn_like(x); gres = torch.randn_like(x)
t_b2_v3 = bench(lambda: (DF._launch_bwd(x, w, rstd, [g1, g2], None, None)[0] + gres))
for rows in (16, 32, 64):
    for br in (1, 2, 4):
        if br > rows: continue
        for nw in (8, 16):
            dx = torch.empty_like(x); dw = torch.zeros_like(w)
            t_b2 = bench(lambda rows=rows, br=br, nw=nw: (dw.zero_(), EV4._fork_bwd_3x1024_atomic[(triton.cdiv(M, rows),)](x, w, rstd, g1, g2, x, gres, dx, dw, M, NG=2, HAS_RES=True, ROWS=rows, BR=br, num_warps=nw, num_stages=2)))
            print(f'fork2+res bwd: V3={t_b2_v3} ms | V4(ROWS={rows},BR={br},w={nw})={t_b2} ms ({t_b2_v3/t_b2:.2f}x)')
