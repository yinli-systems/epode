import torch, triton, triton.language as tl
import video_model_ce_triton as VCT
import extreme_v4 as EV4
import deep_gemm

print('deep_gemm exports:', [x for x in dir(deep_gemm) if 'gemm' in x or 'fp8' in x or 'bf16' in x])

def bench(fn, w=8, r=25):
    for _ in range(w): fn()
    torch.cuda.synchronize()
    s = [torch.cuda.Event(enable_timing=True) for _ in range(r)]
    e = [torch.cuda.Event(enable_timing=True) for _ in range(r)]
    for i in range(r): s[i].record(); fn(); e[i].record()
    torch.cuda.synchronize()
    return round(sorted(s[i].elapsed_time(e[i]) for i in range(r))[r//2], 4)

# 1. Fast MUFU exp2 Softcap CE vs libdevice.tanh _ce_l1_tuned!
@triton.jit
def _fast_tanh_scaled(x, TWO_OVER_CAP: tl.constexpr):
    # tanh(x / CAP) = (exp(2x/CAP) - 1) / (exp(2x/CAP) + 1), clamped at |x/CAP| <= 20 so exp2 never overflows!
    LOG2E: tl.constexpr = 1.4426950408889634
    t = tl.minimum(tl.maximum(x * TWO_OVER_CAP, -40.0), 40.0)
    e2 = tl.math.exp2(t * LOG2E)
    return (e2 - 1.0) / (e2 + 1.0)

@triton.jit
def _ce_fast_mufu(Z, TARGET, LOSS, V: tl.constexpr, CAP: tl.constexpr, TWO_OVER_CAP: tl.constexpr, TILE: tl.constexpr):
    LOG2E: tl.constexpr = 1.4426950408889634
    row = tl.program_id(0)
    cols = tl.arange(0, TILE)
    ptr = Z + row.to(tl.int64) * V
    target = tl.load(TARGET + row)
    tlog = tl.load(ptr + target).to(tl.float32)
    maxval = tl.full((), -float('inf'), tl.float32)
    denom = tl.full((), 0.0, tl.float32)
    for offset in range(tl.cdiv(V, TILE)):
        idx = offset * TILE + cols
        raw = tl.load(ptr + idx, mask=idx < V, other=0.0).to(tl.float32)
        u = _fast_tanh_scaled(raw, TWO_OVER_CAP)
        z = tl.where(idx < V, CAP * u, -float('inf'))
        newmax = tl.maximum(maxval, tl.max(z, 0))
        denom = denom * tl.math.exp2((maxval - newmax) * LOG2E) + tl.sum(tl.math.exp2((z - newmax) * LOG2E), 0)
        maxval = newmax
    tl.store(LOSS + row, maxval + tl.log(denom) - CAP * _fast_tanh_scaled(tlog, TWO_OVER_CAP))
    inv_d = 1.0 / denom
    for offset in range(tl.cdiv(V, TILE)):
        idx = offset * TILE + cols
        raw = tl.load(ptr + idx, mask=idx < V, other=0.0).to(tl.float32)
        u = _fast_tanh_scaled(raw, TWO_OVER_CAP)
        grad = (tl.math.exp2((CAP * u - maxval) * LOG2E) * inv_d - (idx == target).to(tl.float32)) * (1.0 - u * u)
        tl.store(ptr + idx, grad.to(tl.bfloat16), mask=idx < V)

z0 = torch.randn(32768, 65536, device='cuda', dtype=torch.bfloat16) * 8.0
tgt = torch.randint(0, 65536, (32768,), device='cuda', dtype=torch.int64)
z_ref = z0.clone(); l_ref, _ = EV4.softcap_ce_v4_inplace(z_ref, tgt, 30.0)
z_muf = z0.clone(); losses = torch.empty(32768, device='cuda', dtype=torch.float32)
_ce_fast_mufu[(32768,)](z_muf, tgt, losses, V=65536, CAP=30.0, TWO_OVER_CAP=2.0/30.0, TILE=4096, num_warps=8)
l_muf = losses.sum()
print(f'CE MUFU accuracy: loss_rel={float((l_ref-l_muf).abs()/l_ref.abs()):.2e}, grad_max_abs={float((z_ref.float()-z_muf.float()).abs().max()):.2e}')
t_ref = bench(lambda: EV4.softcap_ce_v4_inplace(z_ref, tgt, 30.0), 5, 15)
for tile in (4096, 8192, 16384):
    for nw in (8, 16):
        t_m = bench(lambda tile=tile, nw=nw: (_ce_fast_mufu[(32768,)](z_muf, tgt, losses, V=65536, CAP=30.0, TWO_OVER_CAP=2.0/30.0, TILE=tile, num_warps=nw), losses.sum()), 5, 15)
        print(f'CE 32Kx65K: libdevice={t_ref} ms | MUFU(tile={tile}, w={nw})={t_m} ms ({t_ref/t_m:.2f}x)')

# 2. Non-atomic _fork_bwd_3x1024_part (ROWS=32/64, BR=1/2/4) vs atomic!
@triton.jit
def _fork_bwd_3x1024_part(X, W, RSTD, G1, G2, G3, GRES, DX, DWP, M,
                          NG: tl.constexpr, HAS_RES: tl.constexpr, ROWS: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    c0 = tl.arange(0, 1024); c1 = 1024 + c0; c2 = 2048 + c0
    w0 = tl.load(W + c0).to(tl.float32)[None, :]
    w1 = tl.load(W + c1).to(tl.float32)[None, :]
    w2 = tl.load(W + c2).to(tl.float32)[None, :]
    dw0 = tl.zeros([1024], dtype=tl.float32); dw1 = tl.zeros([1024], dtype=tl.float32); dw2 = tl.zeros([1024], dtype=tl.float32)
    for i in range(0, ROWS, BR):
        rows = pid * ROWS + i + tl.arange(0, BR)
        rm = rows < M
        r64 = rows.to(tl.int64)[:, None] * 3072
        r = tl.load(RSTD + rows, mask=rm, other=0.0)[:, None]
        x0 = tl.load(X + r64 + c0[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        x1 = tl.load(X + r64 + c1[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        x2 = tl.load(X + r64 + c2[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        g0 = tl.load(G1 + r64 + c0[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        g1 = tl.load(G1 + r64 + c1[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        g2 = tl.load(G1 + r64 + c2[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        if NG >= 2:
            g0 += tl.load(G2 + r64 + c0[None, :], mask=rm[:, None], other=0.).to(tl.float32)
            g1 += tl.load(G2 + r64 + c1[None, :], mask=rm[:, None], other=0.).to(tl.float32)
            g2 += tl.load(G2 + r64 + c2[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        if NG >= 3:
            g0 += tl.load(G3 + r64 + c0[None, :], mask=rm[:, None], other=0.).to(tl.float32)
            g1 += tl.load(G3 + r64 + c1[None, :], mask=rm[:, None], other=0.).to(tl.float32)
            g2 += tl.load(G3 + r64 + c2[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        xh0 = x0 * r; xh1 = x1 * r; xh2 = x2 * r
        gw0 = g0 * w0; gw1 = g1 * w1; gw2 = g2 * w2
        cdot = (tl.sum(gw0 * xh0, axis=1) + tl.sum(gw1 * xh1, axis=1) + tl.sum(gw2 * xh2, axis=1)) * (1.0 / 3072.0)
        dx0 = r * (gw0 - xh0 * cdot[:, None]); dx1 = r * (gw1 - xh1 * cdot[:, None]); dx2 = r * (gw2 - xh2 * cdot[:, None])
        if HAS_RES:
            dx0 += tl.load(GRES + r64 + c0[None, :], mask=rm[:, None], other=0.).to(tl.float32)
            dx1 += tl.load(GRES + r64 + c1[None, :], mask=rm[:, None], other=0.).to(tl.float32)
            dx2 += tl.load(GRES + r64 + c2[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        tl.store(DX + r64 + c0[None, :], dx0.to(tl.bfloat16), mask=rm[:, None])
        tl.store(DX + r64 + c1[None, :], dx1.to(tl.bfloat16), mask=rm[:, None])
        tl.store(DX + r64 + c2[None, :], dx2.to(tl.bfloat16), mask=rm[:, None])
        dw0 += tl.sum(g0 * xh0, axis=0); dw1 += tl.sum(g1 * xh1, axis=0); dw2 += tl.sum(g2 * xh2, axis=0)
    p64 = pid.to(tl.int64) * 3072
    tl.store(DWP + p64 + c0, dw0); tl.store(DWP + p64 + c1, dw1); tl.store(DWP + p64 + c2, dw2)

M = 65536; D = 3072
x = torch.randn(M, D, device='cuda', dtype=torch.bfloat16)
w = torch.randn(D, device='cuda', dtype=torch.float32)
rstd = torch.randn(M, device='cuda', dtype=torch.float32)
g1 = torch.randn_like(x); g2 = torch.randn_like(x); g3 = torch.randn_like(x); gres = torch.randn_like(x)
t_at_ng3 = bench(lambda: EV4.launch_fork_bwd_v4(x, w, rstd, [g1, g2, g3], gres))
for rows in (16, 32, 64):
    for br in (1, 2, 4):
        if br > rows: continue
        for nw in (8, 16):
            np_ = triton.cdiv(M, rows)
            dx = torch.empty_like(x); dwp = torch.empty((np_, D), device='cuda', dtype=torch.float32)
            t_p = bench(lambda rows=rows, br=br, nw=nw, np_=np_: (_fork_bwd_3x1024_part[(np_,)](x, w, rstd, g1, g2, g3, gres, dx, dwp, M, NG=3, HAS_RES=True, ROWS=rows, BR=br, num_warps=nw), dwp.sum(0)))
            print(f'fork3+res bwd: atomic={t_at_ng3} ms | part(ROWS={rows},BR={br},w={nw})={t_p} ms ({t_at_ng3/t_p:.2f}x)')
