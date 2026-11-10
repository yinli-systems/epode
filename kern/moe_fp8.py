"""FP8 expert path for the take5_v4 MoE (opt-in: moe_fp8.install()).

Forward and data-gradient GEMMs of the routed experts run in row-wise FP8 (fp8_grouped.gmm_fwd, Triton/TMA, sm103);
the weight-gradient GEMMs stay in bf16 (torch._grouped_mm) so the optimizer sees bf16-exact gradients. Quantization is
fused into the kernels that produce each FP8 operand:
  gather + quant      token rows -> padded expert rows, written as bf16 (kept for the wgrad) and FP8 + row scale
  SwiGLU + quant      y = silu(a) * b * gate, written as FP8 + row scale only (bf16 y is recomputed in backward)
  SwiGLU bwd + quant  dh written as bf16 (wgrad) and FP8 + row scale (dgrad); gate gradient fused
  grad gather + quant same gather kernel on the incoming gradient
Expert weights are quantized once per optimizer step (cache keyed on the bf16 tensor's version counter).
Every expert group is padded to a multiple of 128 rows so each 128-row GEMM tile belongs to one expert.
"""
import torch, triton
import triton.language as tl
import torch.nn.functional as F
import keyframe_train_take5_v4 as K
from fp8_grouped import gmm_fwd, quant_rows, tile_experts, TILE
from swiglu14 import gated_swiglu


@triton.jit
def _gather_quant(X, SRC, XP, XQ, S, N, D, BD: tl.constexpr, BR: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    src = tl.load(SRC + r)
    ok = src < N
    c = tl.arange(0, BD); cm = c < D
    m = ok[:, None] & cm[None, :]
    x = tl.load(X + src[:, None].to(tl.int64) * D + c[None, :], mask=m, other=0.).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12) / 448.0
    off = r[:, None].to(tl.int64) * D + c[None, :]
    tl.store(XP + off, x.to(tl.bfloat16), mask=cm[None, :])
    tl.store(XQ + off, (x / s[:, None]).to(tl.float8e4nv), mask=cm[None, :])
    tl.store(S + r, s)


def gather_quant(x, src):
    """xp[r] = x[src[r]] (zero row where src == N): bf16 copy, FP8 copy and per-row scale."""
    N, D = x.shape; Mp = src.numel()
    xp = torch.empty(Mp, D, device=x.device, dtype=torch.bfloat16)
    xq = torch.empty(Mp, D, device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty(Mp, device=x.device, dtype=torch.float32)
    BD = triton.next_power_of_2(D); BR = max(1, 4096 // BD)
    _gather_quant[(Mp // BR,)](x, src, xp, xq, s, N, D, BD=BD, BR=BR, num_warps=8)
    return xp, xq, s


@triton.jit
def _swiglu_quant(H, W, YQ, S, M, Fd: tl.constexpr, BF: tl.constexpr, BM: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM); c = tl.arange(0, BF)
    m = (r[:, None] < M) & (c[None, :] < Fd)
    base = r[:, None].to(tl.int64) * (2 * Fd) + c[None, :]
    a = tl.load(H + base, mask=m, other=0.).to(tl.float32); b = tl.load(H + base + Fd, mask=m, other=0.).to(tl.float32)
    y = a * tl.sigmoid(a) * b * tl.load(W + r, mask=r < M, other=0.).to(tl.float32)[:, None]
    s = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-12) / 448.0
    tl.store(YQ + r[:, None].to(tl.int64) * Fd + c[None, :], (y / s[:, None]).to(tl.float8e4nv), mask=m)
    tl.store(S + r, s, mask=r < M)


def swiglu_quant(h, w):
    M, F2 = h.shape; Fd = F2 // 2
    yq = torch.empty(M, Fd, device=h.device, dtype=torch.float8_e4m3fn); s = torch.empty(M, device=h.device, dtype=torch.float32)
    BF = triton.next_power_of_2(Fd); BM = max(1, 4096 // BF)
    _swiglu_quant[(triton.cdiv(M, BM),)](h, w, yq, s, M, Fd, BF=BF, BM=BM, num_warps=8)
    return yq, s


@triton.jit
def _swiglu_bwd_quant(H, W, G, DH, DHQ, S, DW, M, Fd: tl.constexpr, BF: tl.constexpr, BM: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM); c = tl.arange(0, BF)
    m = (r[:, None] < M) & (c[None, :] < Fd)
    r64 = r[:, None].to(tl.int64); base = r64 * (2 * Fd) + c[None, :]
    a = tl.load(H + base, mask=m, other=0.).to(tl.float32); b = tl.load(H + base + Fd, mask=m, other=0.).to(tl.float32)
    g = tl.load(G + r64 * Fd + c[None, :], mask=m, other=0.).to(tl.float32)
    w = tl.load(W + r, mask=r < M, other=0.).to(tl.float32)
    sg = tl.sigmoid(a); sa = a * sg
    tl.store(DW + r, tl.sum(g * sa * b, axis=1), mask=r < M)
    gw = g * w[:, None]
    da = gw * b * (sg + sa * (1 - sg)); db = gw * sa
    s = tl.maximum(tl.maximum(tl.max(tl.abs(da), axis=1), tl.max(tl.abs(db), axis=1)), 1e-12) / 448.0
    tl.store(DH + base, da.to(tl.bfloat16), mask=m); tl.store(DH + base + Fd, db.to(tl.bfloat16), mask=m)
    tl.store(DHQ + base, (da / s[:, None]).to(tl.float8e4nv), mask=m); tl.store(DHQ + base + Fd, (db / s[:, None]).to(tl.float8e4nv), mask=m)
    tl.store(S + r, s, mask=r < M)


def swiglu_bwd_quant(h, w, g):
    M, F2 = h.shape; Fd = F2 // 2
    dh = torch.empty_like(h); dhq = torch.empty(M, F2, device=h.device, dtype=torch.float8_e4m3fn)
    s = torch.empty(M, device=h.device, dtype=torch.float32); dw = torch.empty(M, device=h.device, dtype=torch.float32)
    BF = triton.next_power_of_2(Fd); BM = max(1, 4096 // BF)
    _swiglu_bwd_quant[(triton.cdiv(M, BM),)](h, w, g.contiguous(), dh, dhq, s, dw, M, Fd, BF=BF, BM=BM, num_warps=8)
    return dh, dhq, s, dw


_WCACHE = {}


def _qw(w):
    """Row-wise FP8 of an expert weight (E, out, in) for the forward GEMM, and of its transpose for the dgrad GEMM."""
    key = (w.data_ptr(), tuple(w.shape)); hit = _WCACHE.get(key)
    if hit is not None and hit[0] == w._version:
        return hit[1]
    E, O, I = w.shape
    with torch.no_grad():
        q, s = quant_rows(w.detach().reshape(E * O, I))
        qt, st = quant_rows(w.detach().transpose(1, 2).contiguous().reshape(E * I, O))
    out = (q.view(E, O, I), s.view(E, O), qt.view(E, I, O), st.view(E, I))
    _WCACHE[key] = (w._version, out)
    return out


class FP8Experts(torch.autograd.Function):
    """y[n] = sum over token n's k routed slots of expert(x[n]) * gate; x (N, d) bf16 -> y (N, d) bf16."""
    @staticmethod
    def forward(ctx, x, wp, w13, w2, src, inv_p, offs, tile_e, k):
        xp, xq, sx = gather_quant(x, src)
        q13, s13, _, _ = _qw(w13); q2, s2, _, _ = _qw(w2)
        h = gmm_fwd(xq, sx, q13, s13, tile_e)
        yq, sy = swiglu_quant(h, wp)
        o = gmm_fwd(yq, sy, q2, s2, tile_e)
        N = x.shape[0]
        y = o[inv_p].view(N, k, -1).sum(1)
        ctx.save_for_backward(xp, h, wp, w13, w2, src, inv_p, offs, tile_e); ctx.k = k; ctx.N = N
        return y

    @staticmethod
    def backward(ctx, gy):
        xp, h, wp, w13, w2, src, inv_p, offs, tile_e = ctx.saved_tensors; k, N = ctx.k, ctx.N
        do, doq, sdo = gather_quant(gy.contiguous().to(torch.bfloat16), src)
        _, _, q2t, s2t = _qw(w2); _, _, q13t, s13t = _qw(w13)
        dy = gmm_fwd(doq, sdo, q2t, s2t, tile_e)                                  # (Mp, F)
        y = gated_swiglu(h, wp)                                                   # recompute bf16 activations
        dw2 = torch._grouped_mm(do.t(), y, offs=offs)                             # (E, d, F)
        dh, dhq, sdh, dwp = swiglu_bwd_quant(h, wp, dy)
        dw13 = torch._grouped_mm(dh.t(), xp, offs=offs)                           # (E, 2F, d)
        dxp = gmm_fwd(dhq, sdh, q13t, s13t, tile_e)                               # (Mp, d)
        dx = dxp[inv_p].view(N, k, -1).sum(1)
        return dx, dwp.view_as(wp).to(wp.dtype), dw13.to(w13.dtype), dw2.to(w2.dtype), None, None, None, None, None


@torch._dynamo.disable
def experts_fp8(x, wp, w13, w2, src, inv_p, offs, tile_e, k):
    return FP8Experts.apply(x, wp, w13, w2, src, inv_p, offs, tile_e, k)


def moe_forward(s, x):
    c, shp = s.c, x.shape
    x = x.reshape(-1, shp[-1])
    N, E, k = x.size(0), c.n_exp, c.top_k
    with torch.autocast("cuda", enabled=False):
        scores = torch.sigmoid(F.linear(x.float(), s.router.float()))
    idx = torch.topk(scores + s.bias, k, dim=-1).indices
    w = scores.gather(-1, idx)
    w = w / w.sum(-1, keepdim=True)
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.histc(flat.float(), bins=E, min=0, max=E - 1)
    ci = counts.to(torch.int64)
    pc = ((ci + TILE - 1) // TILE * TILE).clamp(min=TILE)
    Mp = N * k + TILE * E
    pend = pc.cumsum(0)
    pend[-1:].fill_(Mp)
    pstart = pend - pc
    e_sorted = flat[order]
    pos = pstart[e_sorted] + torch.arange(N * k, device=x.device) - (ci.cumsum(0) - ci)[e_sorted]
    src = torch.full((Mp,), N, dtype=torch.int64, device=x.device).index_copy_(0, pos, order // k)
    inv_p = torch.empty_like(pos).scatter_(0, order, pos)
    offp = pend.to(torch.int32)
    tile_e = tile_experts(offp, Mp)
    wp = torch.zeros(Mp, device=x.device, dtype=torch.bfloat16).index_copy(0, pos, w.reshape(-1)[order].to(torch.bfloat16)).unsqueeze(-1)
    y = experts_fp8(x.bfloat16().contiguous(), wp, s.w13, s.w2, src, inv_p, offp, tile_e, k)
    y = y + s.shared(x.bfloat16()).to(y.dtype)
    f = counts.detach() * (E / (N * k))
    P = (scores / scores.sum(-1, keepdim=True)).mean(0)
    aux = c.aux_alpha * (f * P).sum()
    if torch.is_grad_enabled():
        s.load.add_(counts.detach())
    return y.view(shp), aux


def install():
    K.MoE.forward = moe_forward

