"""deepopt: launch configuration of the frozen fused QK RMSNorm+RoPE kernels (opt-in DEEPOPT_QK="BMf,Wf,BMb,Wb").

Same Triton kernels (qk_norm_rope._forward / _backward / _reduce_dw, unchanged source), same arguments; only rows-per-program
BM and num_warps of the launch differ from the frozen ops (16 rows, 4 warps). Rows are independent: oq/ok/rq/rk/dq/dk are
bit-identical for any BM (tools/bench_qk_cfg.py checks this); the q/k norm-weight gradients are summed over BM-row partials, so
only their FP32 summation order changes. install() rebinds qk_norm_rope.qk_norm_rope, which both the frozen attention forward
and deepopt_fork's copy call by module attribute.
"""
import os
import torch
import triton
from torch.library import triton_op, wrap_triton
import qk_norm_rope as QK

BMF, WF, BMB, WB = (int(v) for v in os.environ.get('DEEPOPT_QK', '16,4,16,4').split(','))


@triton_op("deepopt::qk_fwd", mutates_args=())
def qk_fwd(q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
           eps: float, round_norm: bool, round_grad: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, hq, d = q.shape
    hk = k.shape[2]
    assert d == 128 and q.dtype == k.dtype == torch.bfloat16
    assert qw.dtype == kw.dtype == torch.float32
    assert q.stride(-1) == k.stride(-1) == 1
    assert q.stride(-2) == k.stride(-2) == d
    assert q.stride(0) == t*q.stride(1) and k.stride(0) == t*k.stride(1)
    nq, nk, bm = b*t*hq, b*t*hk, BMF
    oq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    ok = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    rq = torch.empty(nq, device=q.device, dtype=torch.float32)
    rk = torch.empty(nk, device=k.device, dtype=torch.float32)
    wrap_triton(QK._forward)[(triton.cdiv(nq, bm)+triton.cdiv(nk, bm),)](
        q, k, qw, kw, cos, sin, oq, ok, rq, rk, nq, nk, hq, hk, t, q.stride(1), k.stride(1), d, bm, eps, round_norm, num_warps=WF)
    return oq, ok, rq, rk


@triton_op("deepopt::qk_bwd", mutates_args=())
def qk_bwd(q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
           rq: torch.Tensor, rk: torch.Tensor, gq: torch.Tensor, gk: torch.Tensor, round_grad: bool
           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, hq, d = q.shape
    hk = k.shape[2]
    nq, nk, bm = b*t*hq, b*t*hk, BMB
    dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    dk = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    pq = torch.empty((triton.cdiv(nq, bm), d), device=q.device, dtype=torch.float32)
    pk = torch.empty((triton.cdiv(nk, bm), d), device=k.device, dtype=torch.float32)
    wrap_triton(QK._backward)[(pq.shape[0]+pk.shape[0],)](
        q, k, qw, kw, cos, sin, rq, rk, gq.contiguous(), gk.contiguous(), dq, dk, pq, pk,
        nq, nk, hq, hk, t, q.stride(1), k.stride(1), d, bm, round_grad, num_warps=WB)
    return dq, dk, QK._reduce_dw(pq, qw), QK._reduce_dw(pk, kw)


def _setup(ctx, inputs, output):
    q, k, qw, kw, cos, sin, eps, round_norm, round_grad = inputs
    oq, ok, rq, rk = output
    ctx.save_for_backward(q, k, qw, kw, cos, sin, rq, rk)
    ctx.round_grad = round_grad
    ctx.mark_non_differentiable(rq, rk)


def _bwd(ctx, gq, gk, unused_q, unused_k):
    q, k, qw, kw, cos, sin, rq, rk = ctx.saved_tensors
    if gq is None:
        gq = torch.zeros(q.shape, device=q.device, dtype=q.dtype)
    if gk is None:
        gk = torch.zeros(k.shape, device=k.device, dtype=k.dtype)
    dq, dk, dqw, dkw = qk_bwd(q, k, qw, kw, cos, sin, rq, rk, gq, gk, ctx.round_grad)
    return dq, dk, dqw, dkw, None, None, None, None, None


qk_fwd.register_autograd(_bwd, setup_context=_setup)


def qk_norm_rope(q, k, qw, kw, cos, sin, eps, round_norm=True, round_grad=True):
    oq, ok, _, _ = qk_fwd(q, k, qw, kw, cos, sin, float(eps), bool(round_norm), bool(round_grad))
    return oq, ok


def install():
    QK.qk_norm_rope = qk_norm_rope
    return dict(event='deepopt_qk_installed', fwd=[BMF, WF], bwd=[BMB, WB])
