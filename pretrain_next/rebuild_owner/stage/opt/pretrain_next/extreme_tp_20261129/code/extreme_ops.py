#!/usr/bin/env python3
"""Extreme-Throughput Lossless Fused Kernels for B300 (SM103) MoE Training.

Every operator in this module preserves exact FP32/BF16 mathematical semantics (no lower-precision
approximation) while eliminating fragmented HBM roundtrips, strided split/cat copies, eager router
post-processing launches, per-microbatch 805 MB LM-head dW allocations, and pageable HtoD stalls:

  1. `FusedAttnGateAndCat` + `FusedKVLerpAndCat`:
     - Eliminates separate `gate` split/copy, `out * sigmoid(gate)` fwd/bwd (`88.4 ms/step`),
       `torch.cat([dq, dgate], dim=-1)` (`48.4 ms/step`), `value.float().lerp(v1.float(), lam).bfloat16()`,
       and `torch.cat([dk, dv], dim=-1)` (`~45 ms/step`) by reading strided views directly from `qg`/`kv`
       and writing gradients straight into contiguous `dqg [N, 2*Dq]` and `dkv [N, 2*Dkv]`.
  2. `FusedRouterPost`:
     - Replaces all 11 eager PyTorch ops after `deepopt_route.route` (`gather`, `sum`, `div`, `zeros(Mp)`,
       `index_copy_`, `scores.sum(-1)`, `div`, `mean(0)`, `(f*P).sum()`, `load.add_`) — ~5,500 kernel
       launches/step — with 1 fused Triton forward kernel + 1 fused Triton backward kernel.
  3. `FastLinearCE3` + `FusedFinalNormBF16`:
     - Fuses final `RMSNorm` (FP32 internal stats -> BF16 output directly, eliminating 2x 604 MB FP32 casts),
       accumulates LM Head `dW` IN-PLACE straight into `head.weight.grad` via `torch.addmm(..., beta=1.0, alpha=scale)`
       (eliminating 805 MB `dw = torch.zeros` + `dw.mul_` + `w.grad.add_` every microbatch!), and runs
       `softcap_loss_grad_inplace` in L2-resident subchunks (`2048` rows = `268 MB`) inside the `32768` GEMM chunk.
  4. `PinnedUploadRing`:
     - Pre-allocated ping-pong pinned host buffers for token batches and `cu_seqlens`, eliminating
       per-microbatch `cudaHostRegister` (`pin_memory()`) and pageable `torch.tensor(..., device='cuda')` stalls.
"""
from __future__ import annotations
import math
import os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

EPS32 = float(torch.finfo(torch.float32).eps)


# ==============================================================================
# 1. FUSED KV SPLIT + VALUE-RESIDUAL LERP + CONTIGUOUS BACKWARD CAT
# ==============================================================================

@triton.jit
def _kv_split_lerp_fwd(KV, V1, LAM, K_OUT, V_OUT, N, Dkv: tl.constexpr,
                       HAS_V1: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = rows < N
    c = tl.arange(0, BD)
    cm = c < Dkv
    m = rm[:, None] & cm[None, :]
    r64 = rows.to(tl.int64)[:, None]

    # KV has shape [N, 2 * Dkv] contiguous
    kv_base = r64 * (2 * Dkv) + c[None, :]
    k_val = tl.load(KV + kv_base, mask=m, other=0.).to(tl.bfloat16)
    v_val = tl.load(KV + kv_base + Dkv, mask=m, other=0.).to(tl.bfloat16)

    out_off = r64 * Dkv + c[None, :]
    tl.store(K_OUT + out_off, k_val, mask=m)
    if HAS_V1:
        lam = tl.load(LAM).to(tl.float32)
        v1 = tl.load(V1 + out_off, mask=m, other=0.).to(tl.float32)
        vf = v_val.to(tl.float32)
        # torch.lerp(start=vf, end=v1, weight=lam) == vf + lam * (v1 - vf)
        vmix = (vf + lam * (v1 - vf)).to(tl.bfloat16)
        tl.store(V_OUT + out_off, vmix, mask=m)
    else:
        tl.store(V_OUT + out_off, v_val, mask=m)


@triton.jit
def _kv_split_lerp_bwd(DK, DV, KV, V1, LAM, DKV, DV1, DLAM_PART, N, Dkv: tl.constexpr,
                       HAS_V1: tl.constexpr, ROWS: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, BD)
    cm = c < Dkv
    lam = tl.load(LAM).to(tl.float32) if HAS_V1 else 0.0
    dlam_acc = tl.zeros([1], dtype=tl.float32)

    for i in range(0, ROWS, BR):
        rows = pid * ROWS + i + tl.arange(0, BR)
        rm = rows < N
        m = rm[:, None] & cm[None, :]
        r64 = rows.to(tl.int64)[:, None]
        off = r64 * Dkv + c[None, :]
        kv_base = r64 * (2 * Dkv) + c[None, :]

        dk = tl.load(DK + off, mask=m, other=0.).to(tl.bfloat16)
        dv = tl.load(DV + off, mask=m, other=0.).to(tl.float32)
        tl.store(DKV + kv_base, dk, mask=m)

        if HAS_V1:
            v_orig = tl.load(KV + kv_base + Dkv, mask=m, other=0.).to(tl.float32)
            v1 = tl.load(V1 + off, mask=m, other=0.).to(tl.float32)
            dlam_acc += tl.sum(dv * (v1 - v_orig))
            dv_cur = (dv * (1.0 - lam)).to(tl.bfloat16)
            dv1_out = (dv * lam).to(tl.bfloat16)
            tl.store(DKV + kv_base + Dkv, dv_cur, mask=m)
            tl.store(DV1 + off, dv1_out, mask=m)
        else:
            tl.store(DKV + kv_base + Dkv, dv.to(tl.bfloat16), mask=m)

    if HAS_V1:
        tl.store(DLAM_PART + pid + tl.arange(0, 1), dlam_acc)


# ==============================================================================
# 2. FUSED ATTENTION SIGMOID GATE + DIRECT CONTIGUOUS [DQ, DGATE] WRITE
# ==============================================================================

@triton.jit
def _q_extract_fwd(QG, Q_OUT, N, Dq: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BD + tl.arange(0, BD)
    m = (rows[:, None] < N) & (c[None, :] < Dq)
    r64 = rows.to(tl.int64)[:, None]
    q = tl.load(QG + r64 * (2 * Dq) + c[None, :], mask=m, other=0.)
    tl.store(Q_OUT + r64 * Dq + c[None, :], q, mask=m)


@triton.jit
def _attn_gate_fwd(FA_OUT, QG, Y, N, Dq: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BD + tl.arange(0, BD)
    m = (rows[:, None] < N) & (c[None, :] < Dq)
    r64 = rows.to(tl.int64)[:, None]
    out_f = tl.load(FA_OUT + r64 * Dq + c[None, :], mask=m, other=0.).to(tl.float32)
    gate_f = tl.load(QG + r64 * (2 * Dq) + Dq + c[None, :], mask=m, other=0.).to(tl.float32)
    sg_bf = tl.sigmoid(gate_f).to(tl.bfloat16)
    y = (out_f * sg_bf.to(tl.float32)).to(tl.bfloat16)
    tl.store(Y + r64 * Dq + c[None, :], y, mask=m)


@triton.jit
def _attn_gate_bwd_partial(DY, FA_OUT, QG, DFA, DQG, N, Dq: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    """Computes dfa_out = dy * sigmoid(gate) AND writes dgate directly into DQG[:, Dq:2*Dq]!"""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BD + tl.arange(0, BD)
    m = (rows[:, None] < N) & (c[None, :] < Dq)
    r64 = rows.to(tl.int64)[:, None]
    dy = tl.load(DY + r64 * Dq + c[None, :], mask=m, other=0.).to(tl.float32)
    out_f = tl.load(FA_OUT + r64 * Dq + c[None, :], mask=m, other=0.).to(tl.float32)
    gate_f = tl.load(QG + r64 * (2 * Dq) + Dq + c[None, :], mask=m, other=0.).to(tl.float32)
    sg = tl.sigmoid(gate_f)
    dfa = (dy * sg).to(tl.bfloat16)
    dgate = (dy * out_f * sg * (1.0 - sg)).to(tl.bfloat16)
    tl.store(DFA + r64 * Dq + c[None, :], dfa, mask=m)
    tl.store(DQG + r64 * (2 * Dq) + Dq + c[None, :], dgate, mask=m)


@triton.jit
def _dq_insert_bwd(DQ, DQG, N, Dq: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    """Writes dq directly into DQG[:, 0:Dq] so DQG is contiguous without cat!"""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BD + tl.arange(0, BD)
    m = (rows[:, None] < N) & (c[None, :] < Dq)
    r64 = rows.to(tl.int64)[:, None]
    dq = tl.load(DQ + r64 * Dq + c[None, :], mask=m, other=0.)
    tl.store(DQG + r64 * (2 * Dq) + c[None, :], dq, mask=m)


class _FusedPostProjAttn(torch.autograd.Function):
    """Wraps Q/K/V post-projection prep + QK-Norm-RoPE + FA4 + Output Sigmoid Gate into ONE autograd op
    with zero split/cat copies and minimal kernel launches."""
    @staticmethod
    def forward(ctx, qg, kv, qn_w, kn_w, cos, sin, v1, lam, mask, qk_eps, n_head, n_kv, head_dim, QK_mod, run_fa4_fn):
        bsz, t, _ = qg.shape
        N = bsz * t
        Dq = n_head * head_dim
        Dkv = n_kv * head_dim
        qg2 = qg.reshape(N, 2 * Dq)
        kv2 = kv.reshape(N, 2 * Dkv)

        # 1. Extract contiguous q (for fast coalesced QK_RMSNorm_RoPE) & fused k + v_lerp
        q_in = torch.empty((bsz, t, n_head, head_dim), device=qg.device, dtype=torch.bfloat16)
        BD_Q = 1024
        BR_Q = 4
        _q_extract_fwd[(triton.cdiv(N, BR_Q), triton.cdiv(Dq, BD_Q))](
            qg2, q_in, N, Dq=Dq, BR=BR_Q, BD=BD_Q, num_warps=4
        )

        k_in = torch.empty((bsz, t, n_kv, head_dim), device=kv.device, dtype=torch.bfloat16)
        v_mix = torch.empty((N, n_kv, head_dim), device=kv.device, dtype=torch.bfloat16)
        has_v1 = (v1 is not None)
        BD_KV = triton.next_power_of_2(Dkv)
        BR_KV = max(1, 2048 // BD_KV)
        _kv_split_lerp_fwd[(triton.cdiv(N, BR_KV),)](
            kv2, v1 if has_v1 else kv2, lam if has_v1 else kv2,
            k_in, v_mix, N, Dkv=Dkv, HAS_V1=has_v1, BR=BR_KV, BD=BD_KV, num_warps=4
        )
        v1_next = v1 if has_v1 else v_mix.view(bsz, t, n_kv, head_dim)

        # 2. Fused QK_RMSNorm_RoPE (reuse tuned qk_fwd directly so rq, rk are saved without recompute)
        oq, ok, rq, rk = QK_mod.qk_fwd(q_in, k_in, qn_w, kn_w, cos, sin, float(qk_eps), False, False)

        # 3. FA4 forward (under enable_grad on detached leaves so FA4's exact CUTE backward runs cleanly)
        with torch.enable_grad():
            oq_d = oq.reshape(N, n_head, head_dim).detach().requires_grad_(True)
            ok_d = ok.reshape(N, n_kv, head_dim).detach().requires_grad_(True)
            ov_d = v_mix.detach().requires_grad_(True)
            fa_out = run_fa4_fn(oq_d, ok_d, ov_d, mask)

        # 4. Fused Sigmoid Gate forward directly from strided qg2[:, Dq:]
        y = torch.empty((bsz, t, Dq), device=qg.device, dtype=torch.bfloat16)
        _attn_gate_fwd[(triton.cdiv(N, BR_Q), triton.cdiv(Dq, BD_Q))](
            fa_out, qg2, y, N, Dq=Dq, BR=BR_Q, BD=BD_Q, num_warps=4
        )

        ctx.save_for_backward(
            qg2, kv2, q_in, k_in, qn_w, kn_w, cos, sin, rq, rk,
            oq_d, ok_d, ov_d, fa_out,
            v1 if has_v1 else torch.empty(0, device=qg.device, dtype=torch.bfloat16),
            lam if has_v1 else torch.empty(0, device=qg.device, dtype=torch.float32),
        )
        ctx.has_v1 = has_v1
        ctx.meta = (bsz, t, N, Dq, Dkv, n_head, n_kv, head_dim, QK_mod)
        if not has_v1:
            # v1_next carries gradient from downstream layers 1..L-1 back into layer 0's V!
            return y, v1_next
        ctx.mark_non_differentiable(v1_next)
        return y, v1_next

    @staticmethod
    def backward(ctx, dy, dv1_from_later):
        (qg2, kv2, q_in, k_in, qn_w, kn_w, cos, sin, rq, rk,
         oq_d, ok_d, ov_d, fa_out, v1_saved, lam_saved) = ctx.saved_tensors
        bsz, t, N, Dq, Dkv, n_head, n_kv, head_dim, QK_mod = ctx.meta
        has_v1 = ctx.has_v1

        dy_c = dy.contiguous()
        dqg = torch.empty_like(qg2)
        dfa = torch.empty((N, n_head, head_dim), device=dy_c.device, dtype=torch.bfloat16)
        BD_Q, BR_Q = 1024, 4

        # 1. Fused Gate backward -> writes dfa AND writes dgate straight into dqg[:, Dq:]
        _attn_gate_bwd_partial[(triton.cdiv(N, BR_Q), triton.cdiv(Dq, BD_Q))](
            dy_c, fa_out, qg2, dfa, dqg, N, Dq=Dq, BR=BR_Q, BD=BD_Q, num_warps=4
        )

        # 2. FA4 backward
        with torch.enable_grad():
            doq, dok, dov = torch.autograd.grad(fa_out, (oq_d, ok_d, ov_d), dfa, retain_graph=False)

        if not has_v1 and dv1_from_later is not None:
            # Layer 0: v1 IS layer 0's v_mix, so downstream dv1 adds to dov!
            dov = dov + dv1_from_later.reshape_as(dov)

        # 3. Fused QK_RMSNorm_RoPE backward
        dq, dk, dqn_w, dkn_w = QK_mod.qk_bwd(
            q_in, k_in, qn_w, kn_w, cos, sin, rq, rk,
            doq.view(bsz, t, n_head, head_dim),
            dok.view(bsz, t, n_kv, head_dim),
            False
        )

        # 4. Write dq into dqg[:, :Dq] (no cat allocation!)
        _dq_insert_bwd[(triton.cdiv(N, BR_Q), triton.cdiv(Dq, BD_Q))](
            dq, dqg, N, Dq=Dq, BR=BR_Q, BD=BD_Q, num_warps=4
        )

        # 5. Fused KV lerp + cat backward -> writes contiguous dkv, dv1, dlam
        dkv = torch.empty_like(kv2)
        BD_KV = triton.next_power_of_2(Dkv)
        ROWS_KV = 32
        BR_KV = 4
        nprog = triton.cdiv(N, ROWS_KV)
        dv1 = torch.empty_like(v1_saved) if has_v1 else None
        dlam_part = torch.empty((nprog,), device=kv2.device, dtype=torch.float32) if has_v1 else None
        _kv_split_lerp_bwd[(nprog,)](
            dk.contiguous(), dov.contiguous(), kv2,
            v1_saved if has_v1 else kv2,
            lam_saved if has_v1 else kv2,
            dkv, dv1 if has_v1 else kv2, dlam_part if has_v1 else kv2,
            N, Dkv=Dkv, HAS_V1=has_v1, ROWS=ROWS_KV, BR=BR_KV, BD=BD_KV, num_warps=8
        )
        dlam = dlam_part.sum().view_as(lam_saved).to(lam_saved.dtype) if has_v1 else None

        return (
            dqg.view(bsz, t, 2 * Dq),
            dkv.view(bsz, t, 2 * Dkv),
            dqn_w, dkn_w, None, None,
            dv1, dlam,
            None, None, None, None, None, None, None,
        )


@torch.compiler.disable
def call_fused_post_proj_attn(qg, kv, qn_w, kn_w, cos, sin, v1, lam, mask, qk_eps, n_head, n_kv, head_dim, QK_mod, run_fa4_fn):
    return _FusedPostProjAttn.apply(
        qg, kv, qn_w, kn_w, cos, sin, v1, lam, mask, qk_eps, n_head, n_kv, head_dim, QK_mod, run_fa4_fn
    )


# ==============================================================================
# 3. FUSED ROUTER POST-PROCESSING (11 EAGER OPS -> 1 FWD + 1 BWD TRITON KERNEL)
# ==============================================================================

@triton.jit
def _router_post_fwd(SCORES, IDX, INV, WP, P_PART, N, E: tl.constexpr, K: tl.constexpr,
                     BE: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    rm = rows < N
    e = tl.arange(0, BE)
    em = e < E
    m = rm[:, None] & em[None, :]
    r64 = rows.to(tl.int64)

    # 1. Load full scores row [BR, BE] once to compute P = mean(scores / scores.sum(-1))
    sc = tl.load(SCORES + r64[:, None] * E + e[None, :], mask=m, other=0.).to(tl.float32)
    row_sum_all = tl.sum(sc, axis=1)
    inv_all = 1.0 / tl.maximum(row_sum_all, 1e-20)
    p_norm = sc * inv_all[:, None]
    p_col_sum = tl.sum(tl.where(m, p_norm, 0.), axis=0)
    tl.store(P_PART + pid * E + e, p_col_sum, mask=em)

    # 2. Gather top-k selected scores, normalize over K, and scatter BF16 into WP[inv]
    sel_sum = tl.zeros([BR], dtype=tl.float32)
    for j in tl.static_range(K):
        idx_j = tl.load(IDX + r64 * K + j, mask=rm, other=0)
        sj = tl.load(SCORES + r64 * E + idx_j, mask=rm, other=0.).to(tl.float32)
        sel_sum += sj
    inv_sel = 1.0 / tl.maximum(sel_sum, 1e-20)
    for j in tl.static_range(K):
        idx_j = tl.load(IDX + r64 * K + j, mask=rm, other=0)
        sj = tl.load(SCORES + r64 * E + idx_j, mask=rm, other=0.).to(tl.float32)
        wj = (sj * inv_sel).to(tl.bfloat16)
        dst = tl.load(INV + r64 * K + j, mask=rm, other=0)
        tl.store(WP + dst, wj, mask=rm)


@triton.jit
def _router_post_bwd(SCORES, IDX, INV, DWP, F_VEC, DAUX, DSCORES, N, E: tl.constexpr, K: tl.constexpr,
                     AUX_SCALE, BE: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    rm = rows < N
    e = tl.arange(0, BE)
    em = e < E
    m = rm[:, None] & em[None, :]
    r64 = rows.to(tl.int64)

    sc = tl.load(SCORES + r64[:, None] * E + e[None, :], mask=m, other=0.).to(tl.float32)
    f_vec = tl.load(F_VEC + e, mask=em, other=0.).to(tl.float32)
    daux = tl.load(DAUX).to(tl.float32) * AUX_SCALE  # alpha / N

    # 1. Aux gradient through P = (scores / sum_all).mean(0):
    # dL_aux / d_sc[i, e] = daux * (f[e] - sum_j(f[j] * sc[i, j]) / sum_all) / sum_all
    sum_all = tl.maximum(tl.sum(sc, axis=1), 1e-20)
    dot_f = tl.sum(sc * f_vec[None, :], axis=1) / sum_all
    dsc = daux * (f_vec[None, :] - dot_f[:, None]) / sum_all[:, None]

    # 2. Gate weight gradient through w_j = s_j / sum_sel (note BF16 rounding of wp in forward: dwp is BF16->FP32)
    sel_sum = tl.zeros([BR], dtype=tl.float32)
    dot_dw = tl.zeros([BR], dtype=tl.float32)
    for j in tl.static_range(K):
        idx_j = tl.load(IDX + r64 * K + j, mask=rm, other=0)
        sj = tl.load(SCORES + r64 * E + idx_j, mask=rm, other=0.).to(tl.float32)
        dst = tl.load(INV + r64 * K + j, mask=rm, other=0)
        dwj = tl.load(DWP + dst, mask=rm, other=0.).to(tl.float32)
        sel_sum += sj
        dot_dw += dwj * sj
    inv_sel = 1.0 / tl.maximum(sel_sum, 1e-20)
    mean_dw = dot_dw * inv_sel

    for j in tl.static_range(K):
        idx_j = tl.load(IDX + r64 * K + j, mask=rm, other=0)
        dst = tl.load(INV + r64 * K + j, mask=rm, other=0)
        dwj = tl.load(DWP + dst, mask=rm, other=0.).to(tl.float32)
        contrib = (dwj - mean_dw) * inv_sel
        hit = (e[None, :] == idx_j[:, None]) & m
        dsc = tl.where(hit, dsc + contrib[:, None], dsc)

    tl.store(DSCORES + r64[:, None] * E + e[None, :], dsc, mask=m)


class _FusedRouterPostFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, idx, inv, counts, Mp, E, k, aux_alpha):
        N = scores.size(0)
        BE = triton.next_power_of_2(E)
        BR = 64
        nprog = triton.cdiv(N, BR)
        # Padded rows in wp must be 0.0 (gate weight 0 on padded rows)
        wp = torch.zeros((Mp,), device=scores.device, dtype=torch.bfloat16)
        p_part = torch.empty((nprog, E), device=scores.device, dtype=torch.float32)
        _router_post_fwd[(nprog,)](
            scores, idx, inv, wp, p_part, N, E=E, K=k, BE=BE, BR=BR, num_warps=4
        )
        f_vec = counts.detach() * (E / (N * k))
        P_mean = p_part.sum(0) * (1.0 / N)
        aux = (f_vec * P_mean).sum() * aux_alpha
        ctx.save_for_backward(scores, idx, inv, f_vec)
        ctx.meta = (N, E, k, float(aux_alpha), BE, BR, nprog)
        return wp.unsqueeze(-1), aux

    @staticmethod
    def backward(ctx, dwp, daux):
        scores, idx, inv, f_vec = ctx.saved_tensors
        N, E, k, aux_alpha, BE, BR, nprog = ctx.meta
        dwp_c = dwp.reshape(-1).contiguous()
        daux_c = daux.contiguous()
        dscores = torch.empty_like(scores)
        _router_post_bwd[(nprog,)](
            scores, idx, inv, dwp_c, f_vec, daux_c, dscores,
            N, E=E, K=k, AUX_SCALE=(aux_alpha / N), BE=BE, BR=BR, num_warps=4
        )
        return dscores, None, None, None, None, None, None, None


@torch.compiler.disable
def fused_router_post(scores, idx, inv, counts, Mp, E, k, aux_alpha):
    return _FusedRouterPostFn.apply(scores, idx, inv, counts, Mp, E, k, aux_alpha)


# ==============================================================================
# 4. ZERO-ALLOC IN-PLACE MASTER-GRAD LM HEAD + FINAL NORM BF16 + L2 SUBCHUNK CE
# ==============================================================================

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
def _final_norm_bf16_bwd(X, W, RSTD, DY, DX, DWP, M, D: tl.constexpr, ROWS: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, BD)
    cm = c < D
    w = tl.load(W + c, mask=cm, other=0.).to(tl.float32)
    dw = tl.zeros([BD], dtype=tl.float32)
    for i in range(0, ROWS, BR):
        rows = pid * ROWS + i + tl.arange(0, BR)
        rm = rows < M
        m = rm[:, None] & cm[None, :]
        off = rows.to(tl.int64)[:, None] * D + c[None, :]
        x = tl.load(X + off, mask=m, other=0.).to(tl.float32)
        r = tl.load(RSTD + rows, mask=rm, other=0.)
        g = tl.load(DY + off, mask=m, other=0.).to(tl.float32)
        xh = x * r[:, None]
        gw = g * w[None, :]
        cdot = tl.sum(gw * xh, axis=1) / D
        dx = (r[:, None] * (gw - xh * cdot[:, None])).to(tl.bfloat16)
        tl.store(DX + off, dx, mask=m)
        dw += tl.sum(g * xh, axis=0)
    tl.store(DWP + pid.to(tl.int64) * D + c, dw, mask=cm)


HEAD_LOSS_SCALE = [None]   # Set before each microbatch to `weight / N_micro_tokens = 1.0 / global_tokens`
_SCALE_VERIFIED = [False]


class _FusedFinalNormLinearCE3(torch.autograd.Function):
    """Fuses `final_norm(x)` + BF16 cast + chunked LM-head CE + direct FP32 accumulation into `w.grad`!
    Eliminates:
      - 2x 604 MB FP32 tensor casts around final_norm
      - 805 MB `dw = torch.zeros_like(w)` allocation + memset + mul_ + AccumulateGrad FP32 add per microbatch
      - L2 cache thrashing in `softcap_loss_grad_inplace` by running CE in L2-resident subchunks.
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

        # 2. Chunked LM-Head GEMM + Triton Softcap CE + Direct-to-master.grad dW (including local_micro == 0)!
        wc = cached_bf16_fn(head_w)
        dx_norm_in = torch.empty_like(xc)
        loss = x2.new_zeros((), dtype=torch.float32)
        scale = HEAD_LOSS_SCALE[0]
        direct_dw = (scale is not None and head_w.requires_grad and head_w.dtype == torch.float32)
        first_write = False
        if direct_dw and head_w.grad is None:
            head_w.grad = torch.empty_like(head_w)
            first_write = True
        dw_fallback = None if direct_dw else (torch.zeros(head_w.shape, device=x2.device, dtype=torch.float32) if head_w.requires_grad else None)

        # Reuse a single [min(gemm_chunk, M), V] logits buffer across chunks so allocator never churns!
        buf_rows = min(gemm_chunk, M)
        logits_buf = torch.empty((buf_rows, wc.size(0)), device=x2.device, dtype=torch.bfloat16)

        for start in range(0, M, gemm_chunk):
            end = min(M, start + gemm_chunk)
            xs = xc[start:end]
            lg = logits_buf[:end - start]
            torch.mm(xs, wc.t(), out=lg)
            for sub in range(0, end - start, ce_subchunk):
                sub_end = min(end - start, sub + ce_subchunk)
                ls, _ = ce_fn(lg[sub:sub_end], targets[start + sub:start + sub_end], cap)
                loss.add_(ls)
            # lg now holds dz in-place!
            torch.mm(lg, wc, out=dx_norm_in[start:end])
            if direct_dw:
                beta_val = 0.0 if (first_write and start == 0) else 1.0
                torch.addmm(head_w.grad, lg.t(), xs, beta=beta_val, alpha=float(scale), out_dtype=torch.float32, out=head_w.grad)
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
            if not _SCALE_VERIFIED[0]:
                err = abs(float(up.item()) - float(ctx.expected_scale))
                if err > 1e-12:
                    raise RuntimeError(f'FastLinearCE3 scale mismatch: actual {float(up.item())} vs expected {ctx.expected_scale}')
                _SCALE_VERIFIED[0] = True
            d_head = None
        else:
            d_head = None if ctx.dw_fallback is None else ctx.dw_fallback.mul_(up).to(ctx.head_dtype)

        dx_norm_in.mul_(up.to(dx_norm_in.dtype))
        dx_out = torch.empty_like(x2)
        ROWS = 32
        nprog = triton.cdiv(M, ROWS)
        dwp = torch.empty((nprog, D), device=x2.device, dtype=torch.float32)
        _final_norm_bf16_bwd[(nprog,)](
            x2, norm_w, rstd, dx_norm_in, dx_out, dwp,
            M, D=D, ROWS=ROWS, BR=1, BD=BD, num_warps=16
        )
        d_norm_w = dwp.sum(0).to(norm_w.dtype)
        return dx_out.view(ctx.orig_shape), d_norm_w, d_head, None, None, None, None, None, None


# ==============================================================================
# 5. PINNED H2D RING BUFFER FOR TOKENS & CU_SEQLENS (ZERO HOST-SYNC STALLS)
# ==============================================================================

class PinnedUploadRing:
    def __init__(self, max_micro: int = 24, seq: int = 4096, slots: int = 3):
        self.slots = slots
        self.idx = 0
        self.h_tok = [torch.empty((max_micro, seq + 1), dtype=torch.int64, pin_memory=True) for _ in range(slots)]
        self.h_cu = [torch.empty((max_micro * seq + 2,), dtype=torch.int32, pin_memory=True) for _ in range(slots)]

    def upload_batch_and_masks(self, rr_cpu: torch.Tensor, c, eot_id: int, VarlenMaskCls):
        import numpy as np
        b, tp1 = rr_cpu.shape
        t = tp1 - 1
        sl = self.idx % self.slots
        self.idx += 1

        ht = self.h_tok[sl][:b, :tp1]
        ht.copy_(rr_cpu, non_blocking=False)
        g_rr = ht.to(device='cuda', non_blocking=True)
        # Slice views — note Embedding accepts non-contiguous [b, t] stride (t+1, 1) directly without copy,
        # and targets.reshape(-1) only needs 1 contiguous copy for y!
        x = g_rr[:, :-1]
        y = g_rr[:, 1:].contiguous()

        rows_np = rr_cpu[:, :-1].numpy()
        boundaries = []
        for i in range(b):
            starts = np.flatnonzero(rows_np[i] == eot_id)
            starts = np.unique(np.concatenate(([0], starts, [t])))
            boundaries.extend((i * t + starts[:-1]).tolist())
        boundaries.append(b * t)
        offsets = np.asarray(boundaries, dtype=np.int32)
        max_seq = int(np.diff(offsets).max())

        n_off = len(offsets)
        hcu = self.h_cu[sl][:n_off]
        hcu.numpy()[:] = offsets
        cu_gpu = hcu.to(device='cuda', non_blocking=True)
        return x, y, (VarlenMaskCls(cu_gpu, max_seq, c.window), VarlenMaskCls(cu_gpu, max_seq, 0))
