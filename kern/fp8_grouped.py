"""Row-wise FP8 grouped GEMMs for MoE experts on B300 (sm103), written in Triton with TMA.

PyTorch's CUTLASS FP8 grouped GEMM is built for sm100a only and aborts on sm103; Triton compiles for the real GPU.
Scaling is row-wise (one fp32 scale per row of each operand along the contraction), applied once in the epilogue, so
the main loop runs at full FP8 tensor-core rate.

Layout: rows of the token matrix are grouped by expert and every group is padded to a multiple of 128 rows (TILE), so
each 128-row tile belongs to exactly one expert.
  gmm_fwd   C[m, n]   = (A[m, :] . B[e, n, :]) * sa[m] * sb[e, n]             forward and data-gradient GEMMs
  gmm_wgrad O[e, n, k] += (GT[n, rows_e] . XT[k, rows_e]) * sg[e, n] * sx[e, k]   expert weight gradient, fp32 master
                                                                               grad updated in place (no bf16 copy)
"""
import torch, triton
import triton.language as tl

TILE = 128
FP8_MAX = 448.0
def _alloc(size, align, stream):
    return torch.empty(size, device='cuda', dtype=torch.int8)


triton.set_allocator(_alloc)
_SMS = None


def sms():
    global _SMS
    if _SMS is None:
        _SMS = torch.cuda.get_device_properties(0).multi_processor_count
    return _SMS


# ---------------------------------------------------------------- quantization
@triton.jit
def _quant_rows(X, Q, S, R, C, BR: tl.constexpr, BC: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR); rm = r < R
    amax = tl.zeros((BR,), dtype=tl.float32)
    for c0 in range(0, C, BC):
        c = c0 + tl.arange(0, BC)
        x = tl.load(X + r[:, None].to(tl.int64) * C + c[None, :], mask=rm[:, None] & (c[None, :] < C), other=0.).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
    s = tl.maximum(amax, 1e-12) / 448.0
    tl.store(S + r, s, mask=rm)
    for c0 in range(0, C, BC):
        c = c0 + tl.arange(0, BC); m = rm[:, None] & (c[None, :] < C)
        x = tl.load(X + r[:, None].to(tl.int64) * C + c[None, :], mask=m, other=0.).to(tl.float32)
        tl.store(Q + r[:, None].to(tl.int64) * C + c[None, :], (x / s[:, None]).to(tl.float8e4nv), mask=m)


def quant_rows(x):
    """x (R, C) bf16 -> (fp8 (R, C), fp32 scale (R,)) with x ~= q * s[:, None]."""
    R, C = x.shape
    q = torch.empty(R, C, device=x.device, dtype=torch.float8_e4m3fn); s = torch.empty(R, device=x.device, dtype=torch.float32)
    _quant_rows[(triton.cdiv(R, 16),)](x, q, s, R, C, BR=16, BC=512, num_warps=8)
    return q, s


@triton.jit
def _col_amax(X, S, offs, C, BR: tl.constexpr, BC: tl.constexpr):
    """S[e, c] = max |X[rows of group e, c]|."""
    e = tl.program_id(0); c = tl.program_id(1) * BC + tl.arange(0, BC); cm = c < C
    start = tl.where(e == 0, 0, tl.load(offs + e - 1, mask=e > 0, other=0)); end = tl.load(offs + e)
    amax = tl.zeros((BC,), dtype=tl.float32)
    for r0 in range(start, end, BR):
        r = r0 + tl.arange(0, BR)
        x = tl.load(X + r[:, None].to(tl.int64) * C + c[None, :], mask=(r[:, None] < end) & cm[None, :], other=0.).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
    tl.store(S + e * C + c, tl.maximum(amax, 1e-12) / 448.0, mask=cm)


@triton.jit
def _quant_cols_t(X, QT, S, tile_e, M, C, BR: tl.constexpr, BC: tl.constexpr):
    """QT[c, r] = X[r, c] / S[expert(r), c] (transposed FP8 copy for the weight-gradient GEMM)."""
    pr = tl.program_id(0); r = pr * BR + tl.arange(0, BR); c = tl.program_id(1) * BC + tl.arange(0, BC)
    e = tl.load(tile_e + (pr * BR) // 128)
    m = (r[:, None] < M) & (c[None, :] < C)
    x = tl.load(X + r[:, None].to(tl.int64) * C + c[None, :], mask=m, other=0.).to(tl.float32)
    s = tl.load(S + e * C + c, mask=c < C, other=1.)
    q = (x / s[None, :]).to(tl.float8e4nv)
    tl.store(QT + c[None, :].to(tl.int64) * M + r[:, None], q, mask=m)


def quant_cols_t(x, offs, tile_e, E):
    """x (M, C) bf16 grouped by expert -> (fp8 x^T (C, M), fp32 per-expert column scales (E, C))."""
    M, C = x.shape
    s = torch.empty(E, C, device=x.device, dtype=torch.float32)
    _col_amax[(E, triton.cdiv(C, 256))](x, s, offs, C, BR=64, BC=256, num_warps=8)
    qt = torch.empty(C, M, device=x.device, dtype=torch.float8_e4m3fn)
    _quant_cols_t[(triton.cdiv(M, 128), triton.cdiv(C, 64))](x, qt, s, tile_e, M, C, BR=128, BC=64, num_warps=8)
    return qt, s


# ---------------------------------------------------------------- GEMMs
@triton.jit
def _gmm_fwd(A, SA, B, SB, Cc, tile_e, M, N, K, E_N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NUM_SMS: tl.constexpr):
    ad = tl.make_tensor_descriptor(A, shape=[M, K], strides=[K, 1], block_shape=[BM, BK])
    bd = tl.make_tensor_descriptor(B, shape=[E_N, K], strides=[K, 1], block_shape=[BN, BK])
    cd = tl.make_tensor_descriptor(Cc, shape=[M, N], strides=[N, 1], block_shape=[BM, BN])
    tm = M // BM; tn = tl.cdiv(N, BN); kt = tl.cdiv(K, BK)
    for t in tl.range(tl.program_id(0), tm * tn, NUM_SMS, flatten=True, warp_specialize=True):
        pn = t % tn; pm = t // tn                         # consecutive tiles share the A rows (L2 reuse)
        e = tl.load(tile_e + pm)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(kt):
            x = ad.load([pm * BM, k * BK]); w = bd.load([e * N + pn * BN, k * BK])
            acc = tl.dot(x, w.T, acc)
        rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN)
        sa = tl.load(SA + rm); sb = tl.load(SB + e * N + rn, mask=rn < N, other=0.)
        cd.store([pm * BM, pn * BN], (acc * sa[:, None] * sb[None, :]).to(tl.bfloat16))


def gmm_fwd(aq, sa, bq, sb, tile_e):
    """aq (M, K) fp8, sa (M,), bq (E, N, K) fp8, sb (E, N); returns (M, N) bf16. tile_e: expert of each 128-row tile."""
    M, K = aq.shape; E, N, _ = bq.shape
    c = torch.empty(M, N, device=aq.device, dtype=torch.bfloat16)
    triton.set_allocator(_alloc)            # per thread: backward runs on autograd's device thread
    BM, BN, BK = 128, 256, 128
    grid = (min(sms(), (M // BM) * triton.cdiv(N, BN)),)
    _gmm_fwd[grid](aq, sa, bq.view(E * N, K), sb, c, tile_e, M, N, K, E * N, BM=BM, BN=BN, BK=BK, NUM_SMS=sms(), num_stages=3, num_warps=8)
    return c


@triton.jit
def _gmm_wgrad(GT, SG, XT, SX, O, offs, M, N, K, E, BN: tl.constexpr, BK: tl.constexpr, BR: tl.constexpr, NUM_SMS: tl.constexpr):
    gd = tl.make_tensor_descriptor(GT, shape=[N, M], strides=[M, 1], block_shape=[BN, BR])
    xd = tl.make_tensor_descriptor(XT, shape=[K, M], strides=[M, 1], block_shape=[BK, BR])
    od = tl.make_tensor_descriptor(O, shape=[E * N, K], strides=[K, 1], block_shape=[BN, BK])
    tn = tl.cdiv(N, BN); tk = tl.cdiv(K, BK)
    for t in tl.range(tl.program_id(0), E * tn * tk, NUM_SMS):
        e = t // (tn * tk); r = t % (tn * tk); pn = r // tk; pk = r % tk
        start = tl.where(e == 0, 0, tl.load(offs + e - 1, mask=e > 0, other=0)); end = tl.load(offs + e)
        acc = tl.zeros((BN, BK), dtype=tl.float32)
        for m0 in range(start, end, BR):
            g = gd.load([pn * BN, m0]); x = xd.load([pk * BK, m0])
            acc = tl.dot(g, x.T, acc)
        rn = pn * BN + tl.arange(0, BN); rk = pk * BK + tl.arange(0, BK)
        sg = tl.load(SG + e * N + rn, mask=rn < N, other=0.); sx = tl.load(SX + e * K + rk, mask=rk < K, other=0.)
        old = od.load([e * N + pn * BN, pk * BK])
        od.store([e * N + pn * BN, pk * BK], old + acc * sg[:, None] * sx[None, :])


def gmm_wgrad_acc_(out, gt, sg, xt, sx, offs):
    """out (E, N, K) fp32 += per expert (gt[:, rows_e] @ xt[:, rows_e]^T) scaled. gt (N, M) fp8, xt (K, M) fp8."""
    E, N, K = out.shape; M = gt.shape[1]
    BN, BK, BR = 128, 128, 128
    triton.set_allocator(_alloc)
    grid = (min(sms(), E * triton.cdiv(N, BN) * triton.cdiv(K, BK)),)
    _gmm_wgrad[grid](gt, sg, xt, sx, out.view(E * N, K), offs, M, N, K, E, BN=BN, BK=BK, BR=BR, NUM_SMS=sms(), num_stages=4, num_warps=8)
    return out


def tile_experts(offs, M):
    """Expert of every 128-row tile (groups padded to 128) plus a sentinel slot later set to E * N."""
    starts = torch.arange(0, M, TILE, device=offs.device, dtype=torch.int32)
    return torch.searchsorted(offs, starts, right=True).to(torch.int32)

