"""deepopt: attention post-projection fusion without split / cat copies (opt-in DEEPOPT_ATTN=1, used by deepopt_fork).

Starting point: extreme_tp_20261129/code/extreme_ops._FusedPostProjAttn (the existing tool, copied to deepopt/extreme_copy/).
Changes against that version, so that the values follow the compiled reference (what training runs today) and no copy is
added back:
  * q and k go into the frozen QK RMSNorm+RoPE forward as the strided views of the qg / kv projection outputs (as in the
    reference; no contiguous q copy);
  * the QK backward is the frozen _bwd_one arithmetic with strided output addressing, so dq / dk land directly in the
    left halves of d(qg) / d(kv) (no torch.cat, no extra insert pass);
  * gate forward y = out * sigmoid(gate) in FP32 with one BF16 rounding (Inductor's fused kernel; the extreme version
    rounded sigmoid to BF16 first);
  * value residual mixing uses Inductor's lerp lowering (|w| < 0.5 ? w*(e-s)+s : (w-1)*(e-s)+e) in FP32, one rounding;
    its backward is autograd's formula (start: g*(1-w), end: g*w, weight: sum g*(e-s)).
Backward of the gate writes d(out) and d(gate) (the latter straight into d(qg)[:, Dq:]); FA4 backward runs through its
own autograd node (detached leaves, as in the extreme version). Layer 0 returns its value tensor as v1; the gradient that
later layers send to v1 is added to layer 0's dV in FP32 and rounded once (autograd added the BF16 grads before).
"""
import torch
import triton
import triton.language as tl
import qk_norm_rope as QK


@triton.jit
def _qk_bwd_one_s(X, W, C, S, R, G, DX, DW, pid, NR, H: tl.constexpr, T: tl.constexpr, SX: tl.constexpr,
                  SDX: tl.constexpr, D: tl.constexpr, BM: tl.constexpr):
    # = qk_norm_rope._bwd_one (ROUND_GRAD=False) with DX addressed like X: (row // H) * SDX + (row % H) * D + col
    rows = pid * BM + tl.arange(0, BM)
    cols = tl.arange(0, D // 2)
    ok = rows < NR
    xo = (rows // H)[:, None] * SX + (rows % H)[:, None] * D + cols[None, :]
    x0 = tl.load(X + xo, ok[:, None], 0).to(tl.float32)
    x1 = tl.load(X + xo + D // 2, ok[:, None], 0).to(tl.float32)
    go = rows[:, None] * D + cols[None, :]
    g0 = tl.load(G + go, ok[:, None], 0).to(tl.float32)
    g1 = tl.load(G + go + D // 2, ok[:, None], 0).to(tl.float32)
    ro = ((rows // H) % T)[:, None] * (D // 2) + cols[None, :]
    co = tl.load(C + ro, ok[:, None], 0).to(tl.float32)
    si = tl.load(S + ro, ok[:, None], 0).to(tl.float32)
    dz0 = g0*co + g1*si
    dz1 = g1*co - g0*si
    w0 = tl.load(W + cols).to(tl.float32)
    w1 = tl.load(W + cols + D // 2).to(tl.float32)
    r = tl.load(R + rows, ok, 0)
    du0, du1 = dz0 * w0[None, :], dz1 * w1[None, :]
    dot = tl.sum(du0*x0 + du1*x1, 1) / D
    corr = dot * r * r
    dx0 = r[:, None] * (du0-x0*corr[:, None])
    dx1 = r[:, None] * (du1-x1*corr[:, None])
    do = (rows // H)[:, None] * SDX + (rows % H)[:, None] * D + cols[None, :]
    tl.store(DX + do, dx0, ok[:, None])
    tl.store(DX + do + D // 2, dx1, ok[:, None])
    tl.store(DW + pid*D + cols, tl.sum(dz0*x0*r[:, None], 0))
    tl.store(DW + pid*D + cols + D // 2, tl.sum(dz1*x1*r[:, None], 0))


@triton.jit
def _qk_backward_s(Q, K, WQ, WK, C, S, RQ, RK, GQ, GK, DQ, DK, DWQ, DWK, NQ, NK, HQ: tl.constexpr, HK: tl.constexpr,
                   T: tl.constexpr, SQ: tl.constexpr, SK: tl.constexpr, SDQ: tl.constexpr, SDK: tl.constexpr,
                   D: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    nq = tl.cdiv(NQ, BM)
    if pid < nq:
        _qk_bwd_one_s(Q, WQ, C, S, RQ, GQ, DQ, DWQ, pid, NQ, HQ, T, SQ, SDQ, D, BM)
    else:
        _qk_bwd_one_s(K, WK, C, S, RK, GK, DK, DWK, pid-nq, NK, HK, T, SK, SDK, D, BM)


@triton.jit
def _gate_fwd(FA, QG, Y, N, Dq: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BD + tl.arange(0, BD)
    m = (rows[:, None] < N) & (c[None, :] < Dq)
    r64 = rows.to(tl.int64)[:, None]
    o = tl.load(FA + r64 * Dq + c[None, :], mask=m, other=0.).to(tl.float32)
    g = tl.load(QG + r64 * (2 * Dq) + Dq + c[None, :], mask=m, other=0.).to(tl.float32)
    tl.store(Y + r64 * Dq + c[None, :], (o * tl.sigmoid(g)).to(tl.bfloat16), mask=m)


@triton.jit
def _gate_bwd(DY, FA, QG, DFA, DQG, N, Dq: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BD + tl.arange(0, BD)
    m = (rows[:, None] < N) & (c[None, :] < Dq)
    r64 = rows.to(tl.int64)[:, None]
    dy = tl.load(DY + r64 * Dq + c[None, :], mask=m, other=0.).to(tl.float32)
    o = tl.load(FA + r64 * Dq + c[None, :], mask=m, other=0.).to(tl.float32)
    g = tl.load(QG + r64 * (2 * Dq) + Dq + c[None, :], mask=m, other=0.).to(tl.float32)
    sg = tl.sigmoid(g)
    tl.store(DFA + r64 * Dq + c[None, :], (dy * sg).to(tl.bfloat16), mask=m)
    tl.store(DQG + r64 * (2 * Dq) + Dq + c[None, :], ((dy * o) * (sg * (1.0 - sg))).to(tl.bfloat16), mask=m)


@triton.jit
def _v_fwd(KV, V1, LAM, VOUT, N, Dkv: tl.constexpr, HAS_V1: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.arange(0, BD)
    m = (rows[:, None] < N) & (c[None, :] < Dkv)
    r64 = rows.to(tl.int64)[:, None]
    v = tl.load(KV + r64 * (2 * Dkv) + Dkv + c[None, :], mask=m, other=0.).to(tl.float32)
    if HAS_V1:
        e = tl.load(V1 + r64 * Dkv + c[None, :], mask=m, other=0.).to(tl.float32)
        w = tl.load(LAM).to(tl.float32)
        small = tl.abs(w) < 0.5
        coeff = tl.where(small, w, w - 1.0)
        base = tl.where(small, v, e)
        v = coeff * (e - v) + base
    tl.store(VOUT + r64 * Dkv + c[None, :], v.to(tl.bfloat16), mask=m)


@triton.jit
def _v_bwd(DV, KV, V1, LAM, DV1L, DKV, DV1, DLAMP, N, Dkv: tl.constexpr, HAS_V1: tl.constexpr, HAS_LATER: tl.constexpr,
           ROWS: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, BD)
    cm = c < Dkv
    acc = tl.zeros([BR, BD], dtype=tl.float32)
    for i in range(0, ROWS, BR):
        rows = pid * ROWS + i + tl.arange(0, BR)
        m = (rows[:, None] < N) & cm[None, :]
        r64 = rows.to(tl.int64)[:, None]
        g = tl.load(DV + r64 * Dkv + c[None, :], mask=m, other=0.).to(tl.float32)
        if HAS_V1:
            w = tl.load(LAM).to(tl.float32)
            s = tl.load(KV + r64 * (2 * Dkv) + Dkv + c[None, :], mask=m, other=0.).to(tl.float32)
            e = tl.load(V1 + r64 * Dkv + c[None, :], mask=m, other=0.).to(tl.float32)
            tl.store(DKV + r64 * (2 * Dkv) + Dkv + c[None, :], (g * (1.0 - w)).to(tl.bfloat16), mask=m)
            tl.store(DV1 + r64 * Dkv + c[None, :], (g * w).to(tl.bfloat16), mask=m)
            acc += tl.where(m, g * (e - s), 0.)
        else:
            if HAS_LATER:
                g += tl.load(DV1L + r64 * Dkv + c[None, :], mask=m, other=0.).to(tl.float32)
            tl.store(DKV + r64 * (2 * Dkv) + Dkv + c[None, :], g.to(tl.bfloat16), mask=m)
    if HAS_V1:
        tl.store(DLAMP + pid, tl.sum(tl.sum(acc, axis=1), axis=0))


BMQK = 16


class FusedPostProjAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qg, kv, qn_w, kn_w, cos, sin, v1, lam, mask, qk_eps, n_head, n_kv, head_dim, run_fa4):
        bsz, t, _ = qg.shape
        N = bsz * t
        Dq, Dkv = n_head * head_dim, n_kv * head_dim
        qg2, kv2 = qg.reshape(N, 2 * Dq), kv.reshape(N, 2 * Dkv)
        if not (qg2.is_contiguous() and kv2.is_contiguous()):
            raise RuntimeError('deepopt_attn: projection outputs must be contiguous')
        q = qg[..., :Dq].view(bsz, t, n_head, head_dim)          # strided views, exactly what the reference passes
        k = kv[..., :Dkv].view(bsz, t, n_kv, head_dim)
        oq, ok, rq, rk = QK._forward_op(q, k, qn_w, kn_w, cos, sin, float(qk_eps), False, False)
        has_v1 = v1 is not None
        vmix = torch.empty((N, Dkv), device=kv.device, dtype=torch.bfloat16)
        BD = triton.next_power_of_2(Dkv)
        _v_fwd[(triton.cdiv(N, 4),)](kv2, v1 if has_v1 else kv2, lam if has_v1 else kv2, vmix, N, Dkv=Dkv,
                                     HAS_V1=has_v1, BR=4, BD=BD, num_warps=4)
        with torch.enable_grad():
            oq_d = oq.reshape(N, n_head, head_dim).detach().requires_grad_(True)
            ok_d = ok.reshape(N, n_kv, head_dim).detach().requires_grad_(True)
            ov_d = vmix.view(N, n_kv, head_dim).detach().requires_grad_(True)
            fa = run_fa4(oq_d, ok_d, ov_d, mask)
        y = torch.empty((bsz, t, Dq), device=qg.device, dtype=torch.bfloat16)
        _gate_fwd[(triton.cdiv(N, 4), triton.cdiv(Dq, 1024))](fa, qg2, y, N, Dq=Dq, BR=4, BD=1024, num_warps=4)
        e0 = qg.new_empty(0)
        ctx.save_for_backward(qg2, kv2, qn_w, kn_w, cos, sin, rq, rk, oq_d, ok_d, ov_d, fa,
                              v1 if has_v1 else e0, lam if has_v1 else e0.float())
        ctx.has_v1 = has_v1
        ctx.meta = (bsz, t, N, Dq, Dkv, n_head, n_kv, head_dim)
        # Layer 0 returns its value tensor as the new v1 (differentiable: later layers' dv1 comes back as dv1_later).
        # Other layers return an empty placeholder; the caller keeps passing the original v1 tensor itself, so every later
        # layer's gradient reaches it through autograd (the extreme version returned v1 marked non-differentiable, which
        # cuts the value-residual gradient of layers 2..25).
        if has_v1:
            vnew = qg.new_empty(0)
            ctx.mark_non_differentiable(vnew)
        else:
            vnew = vmix.view(bsz, t, n_kv, head_dim)
        return y, vnew

    @staticmethod
    def backward(ctx, dy, dv1_later):
        # dv1_later: gradient of layer 0's returned value tensor (None for the other layers' empty placeholder)
        qg2, kv2, qn_w, kn_w, cos, sin, rq, rk, oq_d, ok_d, ov_d, fa, v1, lam = ctx.saved_tensors
        bsz, t, N, Dq, Dkv, n_head, n_kv, head_dim = ctx.meta
        has_v1 = ctx.has_v1
        dy = dy.contiguous()
        dqg = torch.empty_like(qg2)
        dkv = torch.empty_like(kv2)
        dfa = torch.empty((N, n_head, head_dim), device=dy.device, dtype=torch.bfloat16)
        _gate_bwd[(triton.cdiv(N, 4), triton.cdiv(Dq, 1024))](dy, fa, qg2, dfa, dqg, N, Dq=Dq, BR=4, BD=1024, num_warps=4)
        with torch.enable_grad():
            doq, dok, dov = torch.autograd.grad(fa, (oq_d, ok_d, ov_d), dfa, retain_graph=False)
        nq, nk = N * n_head, N * n_kv
        pq = torch.empty((triton.cdiv(nq, BMQK), head_dim), device=dy.device, dtype=torch.float32)
        pk = torch.empty((triton.cdiv(nk, BMQK), head_dim), device=dy.device, dtype=torch.float32)
        _qk_backward_s[(pq.shape[0] + pk.shape[0],)](qg2, kv2, qn_w, kn_w, cos, sin, rq, rk, doq.contiguous(), dok.contiguous(),
                                                     dqg, dkv, pq, pk, nq, nk, n_head, n_kv, t, 2 * Dq, 2 * Dkv, 2 * Dq, 2 * Dkv,
                                                     head_dim, BMQK, num_warps=4)
        dqn = QK._reduce_dw(pq, qn_w); dkn = QK._reduce_dw(pk, kn_w)
        ROWS, BR = 32, 4
        nprog = triton.cdiv(N, ROWS)
        dv1 = torch.empty_like(v1) if has_v1 else None
        dlamp = torch.empty((nprog,), device=dy.device, dtype=torch.float32) if has_v1 else None
        later = (not has_v1) and dv1_later is not None and dv1_later.numel() > 0
        _v_bwd[(nprog,)](dov.contiguous().view(N, Dkv), kv2, v1 if has_v1 else kv2, lam if has_v1 else kv2,
                         dv1_later.contiguous().view(N, Dkv) if later else kv2, dkv, dv1 if has_v1 else kv2,
                         dlamp if has_v1 else kv2, N, Dkv=Dkv, HAS_V1=has_v1, HAS_LATER=later, ROWS=ROWS, BR=BR,
                         BD=triton.next_power_of_2(Dkv), num_warps=8)
        dlam = dlamp.sum().view_as(lam).to(lam.dtype) if has_v1 else None
        return (dqg.view(bsz, t, 2 * Dq), dkv.view(bsz, t, 2 * Dkv), dqn, dkn, None, None, dv1, dlam,
                None, None, None, None, None, None)


@torch.compiler.disable
def fused_post_proj_attn(qg, kv, qn_w, kn_w, cos, sin, v1, lam, mask, qk_eps, n_head, n_kv, head_dim, run_fa4):
    """Returns (y, v1_next): y = gated attention output (input of the o projection); v1_next = layer 0's value or v1."""
    y, vnew = FusedPostProjAttn.apply(qg, kv, qn_w, kn_w, cos, sin, v1, lam, mask, qk_eps, n_head, n_kv, head_dim, run_fa4)
    return y, (v1 if v1 is not None else vnew)
