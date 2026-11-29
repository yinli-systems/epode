"""deepopt: fused router post-processing (opt-in DEEPOPT_RPOST=1, with DEEPOPT_ROUTE=1 in deepopt_fork's MoE forward).

Copied verbatim from the existing tool extreme_tp_20261129/code/extreme_ops.py (section 3, sha256 of the source file
81f9d01ad92747a5a9df37d467f15a8b94dd450c4e5d00ba32b6914af0a87819; local copy deepopt/extreme_copy/code/extreme_ops.py).
Replaces gather / normalise / zeros(Mp) / index_copy / P = mean(scores / sum) / aux = alpha * sum(f * P) and their backward
by one forward and one backward Triton kernel. Its unit test (tool's raw output): wp and aux forward bit-exact, d(scores)
max diff 2.7e-7.
"""
import torch
import triton
import triton.language as tl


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


def fused_router_post(scores, idx, inv, counts, Mp, E, k, aux_alpha):
    return _FusedRouterPostFn.apply(scores, idx, inv, counts, Mp, E, k, aux_alpha)




# ---------------------------------------------------------------- deepopt: the same kernels as torch.library custom ops
# (traceable by Dynamo inside the compiled MoE region, no graph break; same launch arguments as _FusedRouterPostFn)
@torch.library.custom_op('deepopt::rpost_fwd', mutates_args=())
def rpost_fwd(scores: torch.Tensor, idx: torch.Tensor, inv: torch.Tensor, counts: torch.Tensor, Mp: int, E: int, k: int,
              aux_alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    N = scores.size(0)
    BE = triton.next_power_of_2(E)
    BR = 64
    nprog = triton.cdiv(N, BR)
    wp = torch.zeros((Mp, 1), device=scores.device, dtype=torch.bfloat16)
    p_part = torch.empty((nprog, E), device=scores.device, dtype=torch.float32)
    _router_post_fwd[(nprog,)](scores.contiguous(), idx.contiguous(), inv.contiguous(), wp, p_part, N, E=E, K=k, BE=BE, BR=BR, num_warps=4)
    f_vec = counts.detach() * (E / (N * k))
    P_mean = p_part.sum(0) * (1.0 / N)
    aux = (f_vec * P_mean).sum() * aux_alpha
    return wp, aux


@rpost_fwd.register_fake
def _(scores, idx, inv, counts, Mp, E, k, aux_alpha):
    return scores.new_empty((Mp, 1), dtype=torch.bfloat16), scores.new_empty((), dtype=torch.float32)


@torch.library.custom_op('deepopt::rpost_bwd', mutates_args=())
def rpost_bwd(scores: torch.Tensor, idx: torch.Tensor, inv: torch.Tensor, counts: torch.Tensor, dwp: torch.Tensor,
              daux: torch.Tensor, E: int, k: int, aux_alpha: float) -> torch.Tensor:
    N = scores.size(0)
    BE = triton.next_power_of_2(E)
    BR = 64
    nprog = triton.cdiv(N, BR)
    f_vec = counts.detach() * (E / (N * k))
    dscores = torch.empty_like(scores)
    _router_post_bwd[(nprog,)](scores.contiguous(), idx.contiguous(), inv.contiguous(), dwp.reshape(-1).contiguous(), f_vec,
                               daux.contiguous(), dscores, N, E=E, K=k, AUX_SCALE=(aux_alpha / N), BE=BE, BR=BR, num_warps=4)
    return dscores


@rpost_bwd.register_fake
def _(scores, idx, inv, counts, dwp, daux, E, k, aux_alpha):
    return torch.empty_like(scores)


def _rp_setup(ctx, inputs, output):
    scores, idx, inv, counts, Mp, E, k, aux_alpha = inputs
    ctx.save_for_backward(scores, idx, inv, counts)
    ctx.cfg = (E, k, aux_alpha)


def _rp_bwd(ctx, dwp, daux):
    scores, idx, inv, counts = ctx.saved_tensors
    E, k, aux_alpha = ctx.cfg
    if dwp is None:
        raise RuntimeError('deepopt_rpost: wp must receive a gradient (it feeds the experts)')
    if daux is None:
        daux = torch.zeros((), device=scores.device, dtype=torch.float32)
    return rpost_bwd(scores, idx, inv, counts, dwp, daux, E, k, aux_alpha), None, None, None, None, None, None, None


rpost_fwd.register_autograd(_rp_bwd, setup_context=_rp_setup)
