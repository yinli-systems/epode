"""Fused weighted softcap CE + anti-self-copy unlikelihood for saga_deep_train_sft (opt-in: LC_FAST=ce).

Same math as saga_deep_train_sft.weighted_ce_and_copy_ul (returns ce_weighted_sum, copy_ul_sum, copy_count), faster:
  - the tied head is cast to bf16 once per call instead of once per 2048-row chunk (and again in its recompute),
  - one logits GEMM for all kept rows; two Triton passes compute the softcapped log-sum-exp and write
    d(ce_sum)/d(raw logits) = w * (p - onehot(target)) * (1 - tanh^2) in place, so backward needs no forward recompute,
  - the unlikelihood term (only rows with an active copy distractor) is a small dense correction in backward,
  - dW = dlogits^T @ h is one GEMM over all rows (fp32 accumulation inside the GEMM, one rounding), dh = dlogits @ W.
The incoming scalar gradients of both outputs are applied in backward, so loss scaling is exactly as before.
Memory: the bf16 logits/gradient buffer (rows x vocab, 4.3 GB at 32k rows) lives from forward to backward.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import tanh

TILE = 2048


@triton.jit
def _stats(Z, STATS, V: tl.constexpr, CAP: tl.constexpr, NT: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0); tile = tl.program_id(1)
    col = tile * TILE + tl.arange(0, TILE)
    raw = tl.load(Z + row.to(tl.int64) * V + col, col < V, 0).to(tl.float32)
    z = tl.where(col < V, CAP * tanh(raw / CAP), -float("inf"))
    m = tl.max(z, 0)
    base = STATS + row.to(tl.int64) * (2 * NT)
    tl.store(base + tile, m)
    tl.store(base + NT + tile, tl.sum(tl.exp(z - m), 0))


@triton.jit
def _grad(Z, T, W, LSE, V: tl.constexpr, CAP: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0); tile = tl.program_id(1)
    col = tile * TILE + tl.arange(0, TILE)
    ptr = Z + row.to(tl.int64) * V + col
    raw = tl.load(ptr, col < V, 0).to(tl.float32)
    u = tanh(raw / CAP)
    lse = tl.load(LSE + row); t = tl.load(T + row); w = tl.load(W + row)
    g = w * (tl.exp(CAP * u - lse) - (col == t).to(tl.float32)) * (1 - u * u)
    tl.store(ptr, g.to(tl.bfloat16), col < V)


def _mm_f32(a, b):
    """bf16 GEMM with an fp32 result (no bf16 rounding of the accumulated weight gradient) when torch supports it."""
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    except (TypeError, RuntimeError):
        return (a @ b).float()


def _softcap(raw, cap):
    return cap * torch.tanh(raw.float() / cap)


class _FusedWCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hk, w_head, tk, wk, dk, cap, copy_ul_w, margin):
        n, V = hk.size(0), w_head.size(0)
        hb = hk.to(torch.bfloat16).contiguous()
        wb = w_head.detach().to(torch.bfloat16).contiguous()
        z = hb @ wb.t()                                              # (n, V) bf16 raw logits, overwritten by dlogits below
        nt = triton.cdiv(V, TILE)
        st = torch.empty((n, 2 * nt), device=z.device, dtype=torch.float32)
        _stats[(n, nt)](z, st, V, cap, nt, TILE, num_warps=4)
        mx = st[:, :nt].max(1).values
        lse = mx + torch.log((st[:, nt:] * torch.exp(st[:, :nt] - mx[:, None])).sum(1))
        ar = torch.arange(n, device=z.device)
        nll = lse - _softcap(z[ar, tk], cap)
        ce_s = (nll * wk).sum()
        ul_s = ce_s.new_zeros(())
        act = raw_act = None
        if copy_ul_w > 0.0:
            dm = dk >= 0
            if bool(dm.any()):
                dsafe = dk.clamp(min=0)
                p_copy = torch.exp(_softcap(z[ar, dsafe], cap) - lse).clamp(max=1.0 - 1e-5)
                active = dm & (p_copy > margin)
                ul_s = (-torch.log1p(-p_copy) * active.float()).sum()
                act = active.nonzero().squeeze(1)
                if act.numel():
                    raw_act = z[act].clone()                         # raw logits of the few unlikelihood rows
                else:
                    act = None
        _grad[(n, nt)](z, tk.contiguous(), wk.float().contiguous(), lse.contiguous(), V, cap, TILE, num_warps=4)
        ctx.save_for_backward(z, hb, wb, dk, lse, act if act is not None else z.new_zeros(0, dtype=torch.long),
                              raw_act if raw_act is not None else z.new_zeros(0, V))
        ctx.cap, ctx.hdtype, ctx.has_act = cap, hk.dtype, act is not None
        return ce_s, ul_s

    @staticmethod
    def backward(ctx, g_ce, g_ul):
        z, hb, wb, dk, lse, act, raw_act = ctx.saved_tensors
        dh = (z @ wb).float()
        dW = _mm_f32(z.t(), hb)
        g_ce = g_ce if g_ce is not None else dh.new_zeros(())
        dh.mul_(g_ce); dW.mul_(g_ce)
        if ctx.has_act and g_ul is not None:
            cap = ctx.cap
            u = torch.tanh(raw_act.float() / cap)
            p = torch.exp(cap * u - lse[act, None])
            d = dk[act]
            pd = p.gather(1, d[:, None])[:, 0]
            coef = torch.where(pd < 1.0 - 1e-5, pd / (1.0 - pd), torch.zeros_like(pd))   # clamp blocks the gradient
            oh = torch.zeros_like(p).scatter_(1, d[:, None], 1.0)
            B = (coef[:, None] * (oh - p) * (1 - u * u)).to(torch.bfloat16)
            dh.index_add_(0, act, (B @ wb).float() * g_ul)
            dW.add_((B.t() @ hb[act]).float() * g_ul)
        return dh.to(ctx.hdtype), dW, None, None, None, None, None, None


def weighted_ce_and_copy_ul(h_flat, w_head, targets_flat, weights_flat, distractors_flat, cap, chunk=2048,
                            copy_ul_w=0.0, copy_ul_margin=0.05):
    keep = weights_flat > 0
    if not bool(keep.any()):
        z0 = h_flat.new_zeros((), dtype=torch.float32)
        return z0, z0, 0
    dk = distractors_flat[keep]
    ce_s, ul_s = _FusedWCE.apply(h_flat[keep], w_head, targets_flat[keep], weights_flat[keep], dk,
                                 float(cap), float(copy_ul_w), float(copy_ul_margin))
    return ce_s, ul_s, int((dk >= 0).sum().item())
