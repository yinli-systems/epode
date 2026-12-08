"""deepopt: fused final RMSNorm + LM head + softcap CE with the head dW accumulated straight into the FP32 master grad
(opt-in DEEPOPT_HEAD=1). Copied from the existing tool extreme_tp_20261129/code/extreme_ops.py (section 4,
_FusedFinalNormLinearCE3; source sha256 81f9d01a...; local copy deepopt/extreme_copy/code/extreme_ops.py) with two fixes:
  * backward no longer calls up.item() (a host sync in every micro's backward); the scale check is device-side;
  * the upstream scale multiplies the FP32-widened d(normed x) inside the norm backward kernel (the extreme version did
    dx.mul_ in BF16; the reference widens to FP32 first). With 2^20 tokens per step the scale is a power of two, so both
    are exact here, but this keeps it exact for any batch.
Value of this op: memory (no 805 MB FP32 dW buffer and no FP32 normed x per micro), to allow micro 14.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

EPS32 = float(torch.finfo(torch.float32).eps)


@triton.jit
def _final_norm_bf16_fwd(X, W, Y, RSTD, M, D: tl.constexpr, eps, BR: tl.constexpr, BD: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = rows < M
    c = tl.arange(0, BD)
    cm = c < D
    m = rm[:, None] & cm[None, :]
    off = rows.to(tl.int64)[:, None] * D + c[None, :]
    x = tl.load(X + off, mask=m, other=0.).to(tl.float32)
    ms = tl.sum(x * x, axis=1) / D
    r = libdevice.rsqrt(ms + eps)
    tl.store(RSTD + rows, r, mask=rm)
    w = tl.load(W + c, mask=cm, other=0.).to(tl.float32)
    y = ((x * r[:, None]) * w[None, :]).to(tl.bfloat16)
    tl.store(Y + off, y, mask=m)


@triton.jit
def _final_norm_bf16_bwd(X, W, RSTD, DY, UP, DX, DWP, M, D: tl.constexpr, ROWS: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, BD)
    cm = c < D
    w = tl.load(W + c, mask=cm, other=0.).to(tl.float32)
    up = tl.load(UP).to(tl.float32)
    dw = tl.zeros([BD], dtype=tl.float32)
    for i in range(0, ROWS, BR):
        rows = pid * ROWS + i + tl.arange(0, BR)
        rm = rows < M
        m = rm[:, None] & cm[None, :]
        off = rows.to(tl.int64)[:, None] * D + c[None, :]
        x = tl.load(X + off, mask=m, other=0.).to(tl.float32)
        r = tl.load(RSTD + rows, mask=rm, other=0.)
        g = tl.load(DY + off, mask=m, other=0.).to(tl.float32) * up
        xh = x * r[:, None]
        gw = g * w[None, :]
        cdot = tl.sum(gw * xh, axis=1) / D
        dx = (r[:, None] * (gw - xh * cdot[:, None])).to(tl.bfloat16)
        tl.store(DX + off, dx, mask=m)
        dw += tl.sum(g * xh, axis=0)
    tl.store(DWP + pid.to(tl.int64) * D + c, dw, mask=cm)


HEAD_LOSS_SCALE = [None]   # Set before each microbatch to `weight / N_micro_tokens = 1.0 / global_tokens`


class _FusedFinalNormLinearCE3(torch.autograd.Function):
    """Fuses `final_norm(x)` + BF16 cast + chunked LM-head CE + direct FP32 accumulation into `w.grad`!
    Eliminates:
      - 2x 604 MB FP32 tensor casts around final_norm
      - 805 MB `dw = torch.zeros_like(w)` allocation + memset + mul_ + AccumulateGrad FP32 add per microbatch
      - L2 cache thrashing in `softcap_loss_grad_inplace` by running CE in L2-resident subchunks (`ce_subchunk=2048`).
    """
    @staticmethod
    def forward(ctx, x_bf16, norm_w, head_w, targets, cap, gemm_chunk, ce_subchunk, cached_bf16_fn, ce_fn):
        orig_shape = x_bf16.shape
        x2 = x_bf16.reshape(-1, orig_shape[-1]).contiguous()
        M, D = x2.shape
        BD = triton.next_power_of_2(D)

        # 1. Fused Final RMSNorm -> BF16 `xc` directly
        xc = torch.empty_like(x2)
        rstd = torch.empty((M,), device=x2.device, dtype=torch.float32)
        _final_norm_bf16_fwd[(triton.cdiv(M, 2),)](
            x2, norm_w, xc, rstd, M, D=D, eps=EPS32, BR=2, BD=BD, num_warps=4
        )

        # 2. Chunked LM-Head GEMM + L2-subchunked Triton Softcap CE + Direct-to-master.grad dW!
        wc = cached_bf16_fn(head_w)
        dx_norm_in = torch.empty_like(xc)
        loss = x2.new_zeros((), dtype=torch.float32)
        scale = HEAD_LOSS_SCALE[0]
        direct_dw = (scale is not None and head_w.requires_grad and head_w.grad is not None and head_w.grad.dtype == torch.float32)
        dw_fallback = None if direct_dw else (torch.zeros(head_w.shape, device=x2.device, dtype=torch.float32) if head_w.requires_grad else None)

        # Reuse a single [min(gemm_chunk, M), V] logits buffer across chunks so allocator never churns!
        buf_rows = min(gemm_chunk, M)
        logits_buf = torch.empty((buf_rows, wc.size(0)), device=x2.device, dtype=torch.bfloat16)

        for start in range(0, M, gemm_chunk):
            end = min(M, start + gemm_chunk)
            xs = xc[start:end]
            lg = logits_buf[:end - start]
            torch.mm(xs, wc.t(), out=lg)
            # L2-resident subchunks for softcap_loss_grad_inplace (2048 x 65536 x 2B = 268 MB -> high L2 hit rate!)
            for sub in range(0, end - start, ce_subchunk):
                sub_end = min(end - start, sub + ce_subchunk)
                ls, _ = ce_fn(lg[sub:sub_end], targets[start + sub:start + sub_end], cap)
                loss.add_(ls)
            # lg now holds dz in-place!
            torch.mm(lg, wc, out=dx_norm_in[start:end])
            if direct_dw:
                torch.addmm(head_w.grad, lg.t(), xs, beta=1.0, alpha=float(scale), out_dtype=torch.float32, out=head_w.grad)
            elif dw_fallback is not None:
                torch.addmm(dw_fallback, lg.t(), xs, beta=1.0, alpha=1.0, out_dtype=torch.float32, out=dw_fallback)

        del logits_buf
        ctx.save_for_backward(x2, norm_w, rstd, dx_norm_in)
        ctx.dw_fallback = dw_fallback
        ctx.direct_dw = direct_dw
        ctx.expected_scale = scale
        ctx.orig_shape = orig_shape
        ctx.head_dtype = head_w.dtype
        return loss / M

    @staticmethod
    def backward(ctx, grad_out):
        x2, norm_w, rstd, dx_norm_in = ctx.saved_tensors
        M, D = x2.shape
        BD = triton.next_power_of_2(D)
        # Upstream grad wrt raw loss_sum is grad_out / M
        up = grad_out.float() / M
        if ctx.direct_dw:
            # deepopt: same check as the extreme version, but device-side (torch._assert_async) instead of up.item(), which
            # synchronised the host in every micro-batch's backward and let the GPU queue run dry.
            torch._assert_async((up - float(ctx.expected_scale)).abs() <= 1e-12)
            d_head = None
        else:
            d_head = None if ctx.dw_fallback is None else ctx.dw_fallback.mul_(up).to(ctx.head_dtype)

        dx_out = torch.empty_like(x2)
        ROWS = 32
        nprog = triton.cdiv(M, ROWS)
        dwp = torch.empty((nprog, D), device=x2.device, dtype=torch.float32)
        _final_norm_bf16_bwd[(nprog,)](
            x2, norm_w, rstd, dx_norm_in, up.reshape(1).contiguous(), dx_out, dwp,
            M, D=D, ROWS=ROWS, BR=1, BD=BD, num_warps=16
        )
        d_norm_w = dwp.sum(0).to(norm_w.dtype)
        return dx_out.view(ctx.orig_shape), d_norm_w, d_head, None, None, None, None, None, None




def install(model, K, global_tokens_per_step):
    """Replace model.forward (instance) by the same embedding + block loop and the fused final norm + head + CE.
    Only training forwards with the pregrad_triton CE backend take the fused path; anything else runs the original."""
    from types import MethodType
    import video_model_perf as VMP
    import video_model_ce_triton as VCT
    HEAD_LOSS_SCALE[0] = 1.0 / float(global_tokens_per_step)
    orig = model.forward

    def forward(s, idx, targets, masks, ckpt_layers=0):
        if not torch.is_grad_enabled() or ckpt_layers > 0 or K.PERF['ce_backend'] != 'pregrad_triton' or not VMP.CE_V2['on']:
            return orig(idx, targets, masks, ckpt_layers=ckpt_layers)
        x = s.emb(idx)
        v1, aux = None, 0.0
        for b in s.blocks:
            m = masks[1] if b.is_global else masks[0]
            x, v1, a = b(x, *s._rope(b), m, v1)
            aux = aux + a
        loss = _FusedFinalNormLinearCE3.apply(x, s.norm.weight, s.head.weight, targets.reshape(-1), s.c.softcap,
                                              K.PERF['ce_chunk'], K.PERF['ce_chunk'], VMP.cached_bf16,
                                              VCT.softcap_loss_grad_inplace)
        return loss, aux

    if not (isinstance(model.norm, torch.nn.RMSNorm) and model.norm.eps is None and model.head.weight is model.emb.weight):
        raise RuntimeError('deepopt_head: expects the tied-head Model12 with a default-eps final RMSNorm')
    model.forward = MethodType(forward, model)
    return dict(event='deepopt_head_installed', loss_scale=HEAD_LOSS_SCALE[0], ce_chunk=K.PERF['ce_chunk'])
