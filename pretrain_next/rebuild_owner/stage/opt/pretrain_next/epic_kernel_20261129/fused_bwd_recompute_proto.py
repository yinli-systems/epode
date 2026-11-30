"""Isolated generalized BF16 Y recompute + SwiGLU backward fusion.
Preserves baseline arithmetic/reduction geometry; gate all five outputs bitwise.
Uses current moe_dg_wgrad._acc (BF16 by default) and changes no optimizer state.
"""
import torch
import triton
import triton.language as tl
import moe_fp8 as M
import moe_dg_wgrad as W

@triton.jit
def _bwd_recompute(H, W, G, Y, DH, DHQ, S, DW, M,
                   Fd: tl.constexpr, BF: tl.constexpr, BM: tl.constexpr):
    # Keep these expressions identical to moe_fp8._swiglu_bwd_quant. Only
    # the Y store is new, using the exact swiglu14._fwd expression/rounding.
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.arange(0, BF)
    m = (r[:, None] < M) & (c[None, :] < Fd)
    r64 = r[:, None].to(tl.int64)
    base = r64 * (2 * Fd) + c[None, :]
    a = tl.load(H + base, mask=m, other=0.).to(tl.float32)
    b = tl.load(H + base + Fd, mask=m, other=0.).to(tl.float32)
    g = tl.load(G + r64 * Fd + c[None, :], mask=m, other=0.).to(tl.float32)
    w = tl.load(W + r, mask=r < M, other=0.).to(tl.float32)
    sg = tl.sigmoid(a)
    sa = a * sg
    y = sa * b * w[:, None]
    tl.store(Y + r64 * Fd + c[None, :], y.to(tl.bfloat16), mask=m)
    tl.store(DW + r, tl.sum(g * sa * b, axis=1), mask=r < M)
    gw = g * w[:, None]
    da = gw * b * (sg + sa * (1 - sg))
    db = gw * sa
    s = tl.maximum(tl.maximum(tl.max(tl.abs(da), axis=1), tl.max(tl.abs(db), axis=1)), 1e-12) / 448.0
    tl.store(DH + base, da.to(tl.bfloat16), mask=m)
    tl.store(DH + base + Fd, db.to(tl.bfloat16), mask=m)
    tl.store(DHQ + base, (da / s[:, None]).to(tl.float8e4nv), mask=m)
    tl.store(DHQ + base + Fd, (db / s[:, None]).to(tl.float8e4nv), mask=m)
    tl.store(S + r, s, mask=r < M)


def fused_bwd_recompute(h, w, g):
    m, f2 = h.shape
    f = f2 // 2
    assert f2 % 2 == 0 and h.is_contiguous() and w.is_contiguous()
    assert h.dtype == w.dtype == g.dtype == torch.bfloat16
    assert tuple(g.shape) == (m, f) and w.numel() == m
    y = torch.empty((m, f), device=h.device, dtype=torch.bfloat16)
    dh = torch.empty_like(h)
    dhq = torch.empty((m, f2), device=h.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(m, device=h.device, dtype=torch.float32)
    dgate = torch.empty(m, device=h.device, dtype=torch.float32)
    bf = triton.next_power_of_2(f)
    bm = max(1, 4096 // bf)
    _bwd_recompute[(triton.cdiv(m, bm),)](
        h, w, g.contiguous(), y, dh, dhq, scale, dgate, m,
        Fd=f, BF=bf, BM=bm, num_warps=8)
    return y, dh, dhq, scale, dgate

def backward(ctx, gy):
    x_saved, h, wp, w13, w2, src, inv_p, offs, tile_e = ctx.saved_tensors; k, N = ctx.k, ctx.N
    do, doq, sdo = M.gather_quant(gy.contiguous().to(torch.bfloat16), src)
    _, _, q2t, s2t = M._qw(w2); _, _, q13t, s13t = M._qw(w13)
    dy = M.gmm_fwd(doq, sdo, q2t, s2t, tile_e)
    del doq, sdo
    y, dh, dhq, sdh, dwp = fused_bwd_recompute(h, wp, dy)
    del dy
    dw2 = None if W._acc(do, y, w2, offs) else torch._grouped_mm(do.t(), y, offs=offs)
    del do, y
    xp = x_saved if ctx.save_gathered else M.gather_bf16(x_saved, src)
    dw13 = None if W._acc(dh, xp, w13, offs) else torch._grouped_mm(dh.t(), xp, offs=offs)  # (E, 2F, d)
    del xp, dh
    dxp = M.gmm_fwd(dhq, sdh, q13t, s13t, tile_e)
    del dhq, sdh
    dx = M.combine_rows(dxp, inv_p, N, k)
    return (dx, dwp.view_as(wp).to(wp.dtype), None if dw13 is None else dw13.to(w13.dtype),
            None if dw2 is None else dw2.to(w2.dtype), None, None, None, None, None)


def install(shadow=None, emit=print):
    original = M.FP8Experts.backward
    M.FP8Experts.backward = staticmethod(backward)
    emit(dict(event='experimental_fused_bwd_recompute', fp8_wgrad=False,
              reduction_layout='baseline', requires_bitwise_gate=True))
    return original
