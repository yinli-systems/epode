"""Fused Triton NVFP4 quantisation for nvfp4_linear.py (B300 / sm103, Triton 3.6).

quantize(x, sr, two_d, rht, trans) -> (packed float4_e2m1fn_x2 (R, C/2), scales e4m3 in cuBLASLt blocked layout (flat),
global fp32 scale tensor). Same math as nvfp4_linear.quantize (the torch reference): same block amax, same e4m3 scale
rounding, same e2m1 round-to-nearest (ties away from zero), so the RTN outputs are bit-identical to the reference.
  trans: x is read transposed (output rows = x columns) straight from memory, no transpose copy;
  rht:   16-point Hadamard per block of the contraction dimension, applied BEFORE the kernel with a cuBLAS batched
         matmul over 16-token blocks (a Triton dot -> 3-D reshape -> reduce chain reordered elements: see
         checks/test_nvfp4_triton_gpu.py history); the kernel itself only quantises;
  sr:    stochastic rounding with tl.rand (gradients);
  two_d: one scale per 16 x 16 tile (weights).
Two launches: global amax (atomic max of per-tile maxima), then quantise + pack + swizzled scale store.
"""
import math

import torch
import triton
import triton.language as tl

import nvfp4_linear as REF


@triton.jit
def _load_tile(X, s0, s1, rows, cols, R, C, TRANS: tl.constexpr):
    """[BR, BC] fp32 tile of the (R, C) operand. Non-TRANS: element (r, c) at X + r*s0 + c*s1.
    TRANS: the operand is the transpose of a (C, R) tensor: element (r, c) at X + c*s0 + r*s1, loaded coalesced as
    [BC, BR] and transposed in registers."""
    if TRANS:
        ptr = X + cols[:, None] * s0 + rows[None, :] * s1
        m = (cols[:, None] < C) & (rows[None, :] < R)
        return tl.trans(tl.load(ptr, mask=m, other=0.0).to(tl.float32))
    else:
        ptr = X + rows[:, None] * s0 + cols[None, :] * s1
        m = (rows[:, None] < R) & (cols[None, :] < C)
        return tl.load(ptr, mask=m, other=0.0).to(tl.float32)


@triton.jit
def _rht(x, H, BR: tl.constexpr, BC: tl.constexpr):
    h = tl.load(H + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
    y = tl.dot(tl.reshape(x, (BR * BC // 16, 16)), h, input_precision='ieee')
    return tl.reshape(y, (BR, BC))


@triton.jit
def _amax_kernel(X, s0, s1, R, C, AMAX, H, RHT: tl.constexpr, TRANS: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    x = _load_tile(X, s0, s1, rows, cols, R, C, TRANS)
    if RHT:
        x = _rht(x, H, BR, BC)
    tl.atomic_max(AMAX, tl.max(tl.abs(x)))


@triton.jit
def _e2m1_code(a, rnd, SR: tl.constexpr):
    """|y| clamped to [0, 6] -> magnitude code 0..7 (RTN ties away from zero, or stochastic with uniform rnd)."""
    if SR:
        lo = (a >= 0.5).to(tl.int32) + (a >= 1.0).to(tl.int32) + (a >= 1.5).to(tl.int32) + (a >= 2.0).to(tl.int32) \
            + (a >= 3.0).to(tl.int32) + (a >= 4.0).to(tl.int32) + (a >= 6.0).to(tl.int32)
        lo_v = tl.where(lo <= 4, lo.to(tl.float32) * 0.5, tl.where(lo == 5, 3.0, tl.where(lo == 6, 4.0, 6.0)))
        hi = tl.minimum(lo + 1, 7)
        hi_v = tl.where(hi <= 4, hi.to(tl.float32) * 0.5, tl.where(hi == 5, 3.0, tl.where(hi == 6, 4.0, 6.0)))
        p = tl.minimum(tl.maximum((a - lo_v) / tl.maximum(hi_v - lo_v, 1e-12), 0.0), 1.0)
        return tl.where(rnd < p, hi, lo)
    return (a >= 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a >= 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32) \
        + (a >= 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a >= 5.0).to(tl.int32)


@triton.jit
def _amax_cols_kernel(X, M, N, AMAX, HT, RHT: tl.constexpr, GROUPS: tl.constexpr, BN: tl.constexpr):
    """Global amax of the (optionally Hadamard-transformed along M) source X (M, N) contiguous."""
    m0 = tl.program_id(0) * GROUPS * 16
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    r16 = tl.arange(0, 16)
    if RHT:
        ht = tl.load(HT + r16[:, None] * 16 + r16[None, :])
    mx = tl.zeros((BN,), dtype=tl.float32)
    for gi in tl.static_range(GROUPS):
        rows = m0 + gi * 16 + r16
        x = tl.load(X + rows[:, None] * N + cols[None, :], mask=(rows[:, None] < M) & (cols[None, :] < N), other=0.0).to(tl.float32)
        if RHT:
            x = tl.dot(ht, x, input_precision='ieee')
        mx = tl.maximum(mx, tl.max(tl.abs(x), axis=0))
    tl.atomic_max(AMAX, tl.max(mx))


@triton.jit(do_not_specialize=['seed'])
def _quant_cols_kernel(X, M, N, P, S, AMAX, HT, seed, CB, SR: tl.constexpr, RHT: tl.constexpr, GROUPS: tl.constexpr, BN: tl.constexpr):
    """Quantise X^T for X (M, N) contiguous: output rows = the N columns, contraction = M in blocks of 16 source rows.
    Reads 16 x BN source tiles (coalesced along N); Hadamard per 16-row group as one 16x16 @ 16xBN dot; packs row pairs."""
    m0 = tl.program_id(0) * GROUPS * 16
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    r16 = tl.arange(0, 16)
    if RHT:
        ht = tl.load(HT + r16[:, None] * 16 + r16[None, :])
    g = tl.maximum(tl.load(AMAX) / (6.0 * 448.0), 1e-30)
    cmask = cols < N
    for gi in tl.static_range(GROUPS):
        rows = m0 + gi * 16 + r16
        x = tl.load(X + rows[:, None] * N + cols[None, :], mask=(rows[:, None] < M) & cmask[None, :], other=0.0).to(tl.float32)
        if RHT:
            x = tl.dot(ht, x, input_precision='ieee')
        am = tl.max(tl.abs(x), axis=0)                                   # [BN]: one block per output row (= column)
        s8 = tl.minimum(am / (6.0 * g), 448.0).to(tl.float8e4nv)
        sf = tl.maximum(s8.to(tl.float32) * g, 1e-30)
        y = x / sf[None, :]
        rnd = tl.rand(seed, rows[:, None] * N + cols[None, :]) if SR else y
        code = _e2m1_code(tl.minimum(tl.abs(y), 6.0), rnd, SR) | ((y < 0).to(tl.int32) << 3)    # [16, BN]
        lo_n, hi_n = tl.split(tl.permute(tl.reshape(code, (8, 2, BN)), (0, 2, 1)))          # rows 2i / 2i+1
        packed = (lo_n | (hi_n << 4)).to(tl.uint8)                                          # [8, BN]
        bcol = (m0 // 2) + gi * 8 + tl.arange(0, 8)                                        # byte column in the output row
        tl.store(P + cols[None, :] * (M // 2) + bcol[:, None], packed, mask=cmask[None, :] & (bcol[:, None] < M // 2))
        j = m0 // 16 + gi                                                                   # scale column (16-block index)
        rb, rr = cols // 128, cols % 128
        so = (rb * CB + j // 4) * 512 + (rr % 32) * 16 + (rr // 32) * 4 + (j % 4)
        tl.store(S + so, s8, mask=cmask & (j < M // 16))


@triton.jit(do_not_specialize=['seed'])
def _quant_kernel(X, s0, s1, R, C, P, S, AMAX, H, seed, CB,
                  SR: tl.constexpr, RHT: tl.constexpr, TWO_D: tl.constexpr, TRANS: tl.constexpr,
                  BR: tl.constexpr, BC: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    x = _load_tile(X, s0, s1, rows, cols, R, C, TRANS)
    if RHT:
        x = _rht(x, H, BR, BC)
    g = tl.maximum(tl.load(AMAX) / (6.0 * 448.0), 1e-30)
    xg = tl.reshape(x, (BR, BC // 16, 16))
    am = tl.max(tl.abs(xg), axis=2)                                         # [BR, BC/16]
    if TWO_D:
        am2 = tl.max(tl.reshape(am, (BR // 16, 16, BC // 16)), axis=1)      # [BR/16, BC/16]
        am = tl.reshape(tl.broadcast_to(am2[:, None, :], (BR // 16, 16, BC // 16)), (BR, BC // 16))
    s8 = tl.minimum(am / (6.0 * g), 448.0).to(tl.float8e4nv)
    sf = tl.maximum(s8.to(tl.float32) * g, 1e-30)
    y = xg / sf[:, :, None]
    a = tl.minimum(tl.abs(y), 6.0)
    if SR:
        lo = (a >= 0.5).to(tl.int32) + (a >= 1.0).to(tl.int32) + (a >= 1.5).to(tl.int32) + (a >= 2.0).to(tl.int32) \
            + (a >= 3.0).to(tl.int32) + (a >= 4.0).to(tl.int32) + (a >= 6.0).to(tl.int32)
        lo_v = tl.where(lo <= 4, lo.to(tl.float32) * 0.5, tl.where(lo == 5, 3.0, tl.where(lo == 6, 4.0, 6.0)))
        hi = tl.minimum(lo + 1, 7)
        hi_v = tl.where(hi <= 4, hi.to(tl.float32) * 0.5, tl.where(hi == 5, 3.0, tl.where(hi == 6, 4.0, 6.0)))
        p = tl.minimum(tl.maximum((a - lo_v) / tl.maximum(hi_v - lo_v, 1e-12), 0.0), 1.0)
        offs = tl.reshape(rows[:, None] * C + cols[None, :], (BR, BC // 16, 16))
        code = tl.where(tl.rand(seed, offs) < p, hi, lo)
    else:
        code = (a >= 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a >= 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32) \
            + (a >= 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a >= 5.0).to(tl.int32)
    code = code | ((y < 0).to(tl.int32) << 3)
    pair = tl.reshape(code, (BR, BC // 2, 2))
    lo_n, hi_n = tl.split(pair)
    packed = (lo_n | (hi_n << 4)).to(tl.uint8)
    pc = tl.program_id(1) * (BC // 2) + tl.arange(0, BC // 2)
    tl.store(P + rows[:, None] * (C // 2) + pc[None, :], packed, mask=(rows[:, None] < R) & (pc[None, :] < C // 2))
    j = tl.program_id(1) * (BC // 16) + tl.arange(0, BC // 16)                 # scale column (16-block index)
    rb, rr = rows // 128, rows % 128
    cb, cc = j // 4, j % 4
    so = (rb[:, None] * CB + cb[None, :]) * 512 + (rr[:, None] % 32) * 16 + (rr[:, None] // 32) * 4 + cc[None, :]
    tl.store(S + so, s8, mask=(rows[:, None] < R) & (j[None, :] < C // 16))


_HT = {}


def _h(device):
    if device not in _HT:
        _HT[device] = REF.hadamard16(device).float().contiguous()
    return _HT[device]


CFG = dict(BR=32, BC=128, num_warps=8)          # set by bench_quant_configs(); per-call override allowed


def rht_tokens(x):
    """x (M, C), M % 16 == 0 -> (H^T applied to every block of 16 rows), bf16. Same transform as the reference's
    quantize(x.t(), rht=True), i.e. x^T rows (blocks of 16 along M) times H."""
    M, C = x.shape
    h = _h(x.device).t().to(torch.bfloat16)
    return torch.matmul(h, x.to(torch.bfloat16).view(M // 16, 16, C)).view(M, C)


COLS_CFG = dict(GROUPS=4, BN=128, num_warps=4)


def quantize_cols(x, sr=False, rht=False, GROUPS=None, BN=None, num_warps=None):
    """Quantise x^T for x (M, N) contiguous (contraction over the M rows), Hadamard fused, no transpose copy."""
    GROUPS, BN, num_warps = GROUPS or COLS_CFG['GROUPS'], BN or COLS_CFG['BN'], num_warps or COLS_CFG['num_warps']
    assert x.is_contiguous()
    M, N = x.shape
    dev = x.device
    ht = _h(dev).t().contiguous()
    amax = torch.zeros(1, device=dev, dtype=torch.float32)
    grid = (triton.cdiv(M, GROUPS * 16), triton.cdiv(N, BN))
    _amax_cols_kernel[grid](x, M, N, amax, ht, RHT=rht, GROUPS=GROUPS, BN=BN, num_warps=num_warps)
    RB, CB = math.ceil(N / 128), math.ceil(M // 16 / 4)
    P = torch.empty(N, M // 2, device=dev, dtype=torch.uint8)
    S = torch.zeros(RB * CB * 512, device=dev, dtype=torch.float8_e4m3fn)
    seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if sr else 0
    _quant_cols_kernel[grid](x, M, N, P, S, amax, ht, seed, CB, SR=sr, RHT=rht, GROUPS=GROUPS, BN=BN, num_warps=num_warps)
    g = (amax / (REF.FP4_MAX * REF.E4M3_MAX)).clamp(min=1e-30)
    return P.view(torch.float4_e2m1fn_x2), S, g


def quantize(x, sr=False, two_d=False, rht=False, trans=False, BR=None, BC=None, num_warps=None):
    """x: (R, C) contiguous, or with trans=True the (C, R) contiguous tensor whose transpose is quantised.
    Transposed activations / gradients (no 2D tiles) go to quantize_cols (coalesced, Hadamard fused); transposed weights
    (2D tiles, small) use the register-transpose kernel below."""
    BR, BC, num_warps = BR or CFG['BR'], BC or CFG['BC'], num_warps or CFG['num_warps']
    if trans and not two_d:
        return quantize_cols(x, sr=sr, rht=rht)
    assert not rht, 'rht only on the transposed (wgrad) operands'
    assert x.is_contiguous()
    R, C = (x.shape[1], x.shape[0]) if trans else x.shape
    assert C % BC == 0 or C % 16 == 0
    s0, s1 = x.stride(0), x.stride(1)
    dev = x.device
    grid = (triton.cdiv(R, BR), triton.cdiv(C, BC))
    if trans:
        amax = torch.zeros(1, device=dev, dtype=torch.float32)
        _amax_kernel[grid](x, s0, s1, R, C, amax, _h(dev), RHT=False, TRANS=trans, BR=BR, BC=BC, num_warps=num_warps)
    else:                               # one fused torch reduction; max |bf16| is exact in fp32, identical to the kernel
        amax = torch.linalg.vector_norm(x, ord=float('inf')).float().reshape(1)
    RB, CB = math.ceil(R / 128), math.ceil(C // 16 / 4)
    P = torch.empty(R, C // 2, device=dev, dtype=torch.uint8)
    S = torch.zeros(RB * CB * 512, device=dev, dtype=torch.float8_e4m3fn)
    seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if sr else 0
    _quant_kernel[grid](x, s0, s1, R, C, P, S, amax, _h(dev), seed, CB, SR=sr, RHT=False, TWO_D=two_d, TRANS=trans, BR=BR, BC=BC,
                        num_warps=num_warps)
    g = (amax / (REF.FP4_MAX * REF.E4M3_MAX)).clamp(min=1e-30)
    return P.view(torch.float4_e2m1fn_x2), S, g


import torch.nn.functional as F
_REC = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
_SWZ = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]


def gemm(a, b):
    """a @ b^T with both NVFP4 scale levels applied inside the cuBLASLt GEMM (no extra pass over the output)."""
    (pa, sa, ga), (pb, sb, gb) = a, b
    return F.scaled_mm(pa, pb.t(), scale_a=[sa, ga], scale_recipe_a=_REC, scale_b=[sb, gb], scale_recipe_b=_REC,
                       swizzle_a=_SWZ, swizzle_b=_SWZ, output_dtype=torch.bfloat16)


class NVFP4LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):                     # x (M, K) bf16 contiguous, w (N, K) bf16
        ctx.save_for_backward(x, w)
        return gemm(quantize(x), quantize(w, two_d=True))

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dy = dy.contiguous()
        dx = gemm(quantize(dy, sr=True), quantize(w, two_d=True, trans=True))               # contraction over N
        dw = gemm(quantize(dy, sr=True, rht=True, trans=True), quantize(x, rht=True, trans=True))   # contraction over M
        return dx, dw


@torch.compiler.disable
def nvfp4_linear(x, w):
    shp = x.shape
    return NVFP4LinearFn.apply(x.reshape(-1, shp[-1]).bfloat16().contiguous(), w.bfloat16().contiguous()).view(*shp[:-1], w.size(0))


# ---------------------------------------------------------------------------------------------------------------------
# Production variant (pretrain_next, 2026-11-29): NVFP4 forward + dgrad, BF16 wgrad.
# Same split as the release's FP8 expert path (low precision forward / input gradient, bf16 weight gradient so the
# optimizer sees bf16-exact gradients). Strictly more accurate than the full NVFP4 recipe (whose wgrad is FP4 with RHT +
# SR) and needs only row quantisation: x (round to nearest), dy (stochastic rounding), weights (2D tiles, cached once per
# optimizer step on the bf16 working copy's version counter, also its transposed copy for dgrad).
import weakref
_WQ = {}


def _quant_weight(w):
    key = (w.data_ptr(), tuple(w.shape)); hit = _WQ.get(key)
    if hit is not None and hit[0] == w._version and hit[2]() is w:
        return hit[1]
    with torch.no_grad():
        q = (quantize(w.detach(), two_d=True), quantize(w.detach(), two_d=True, trans=True))
    def drop(ref, key=key):
        cur = _WQ.get(key)
        if cur is not None and cur[2] is ref:
            _WQ.pop(key, None)
    _WQ[key] = (w._version, q, weakref.ref(w, drop))
    return q


def _rowq(x, sr=False):
    # quantize_rows_v2 / _v3 below are EXPERIMENTAL and currently WRONG (not bit-identical, v3 garbage) - not used.
    return quantize(x, sr=sr)


class NVFP4FwdDgradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):                     # x (M, K) bf16 contiguous, w (N, K) bf16 (working copy)
        qw, _ = _quant_weight(w)
        ctx.save_for_backward(x, w)
        return gemm(_rowq(x), qw)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dy = dy.contiguous()
        _, qwt = _quant_weight(w)
        dx = gemm(_rowq(dy, sr=True), qwt)                    # dgrad in NVFP4 (contraction over N)
        dw = dy.t().mm(x)                                     # wgrad in BF16 (as the baseline)
        return dx, dw


@torch.compiler.disable
def nvfp4_linear_fd(x, w):
    shp = x.shape
    return NVFP4FwdDgradFn.apply(x.reshape(-1, shp[-1]).bfloat16().contiguous(), w).view(*shp[:-1], w.size(0))


def install_lin(K, selected_ids):
    """Patch K.lin: weights whose id() is in selected_ids (bf16 working copies) run NVFP4 fwd+dgrad / BF16 wgrad."""
    orig = K.lin

    def lin(x, w):
        if id(w) in selected_ids:
            return nvfp4_linear_fd(x, w)
        return orig(x, w)
    K.lin = lin
    return orig


# ---------------------------------------------------------------------------------------------------------------------
# EXPERIMENTAL, NOT USED (fails the bit-identity test). Row quantisation v2: 128-row x 64-column tiles. The 128 x 4 block scales of such a tile are exactly one contiguous
# 512-byte block of the cuBLASLt layout, so the scale store is one coalesced 512-byte write instead of 512 scattered
# bytes; NT column tiles per program amortise index math. Same arithmetic as _quant_kernel (bit-identical outputs).
@triton.jit(do_not_specialize=['seed'])
def _quant_rows_v2(X, R, C, P, S, AMAX, seed, CB, SR: tl.constexpr, NT: tl.constexpr):
    rows = tl.program_id(0) * 128 + tl.arange(0, 128)
    g = tl.maximum(tl.load(AMAX) / (6.0 * 448.0), 1e-30)
    rmask = rows < R
    r32 = tl.arange(0, 128) % 32; r4 = tl.arange(0, 128) // 32
    for t in tl.static_range(NT):
        ct = tl.program_id(1) * NT + t                              # 64-column tile index (= 4 scale columns)
        cols = ct * 64 + tl.arange(0, 64)
        m = rmask[:, None] & (cols[None, :] < C)
        x = tl.load(X + rows[:, None] * C + cols[None, :], mask=m, other=0.0).to(tl.float32)
        xg = tl.reshape(x, (128, 4, 16))
        am = tl.max(tl.abs(xg), axis=2)                            # [128, 4]
        s8 = tl.minimum(am / (6.0 * g), 448.0).to(tl.float8e4nv)
        y = xg / tl.maximum(s8.to(tl.float32) * g, 1e-30)[:, :, None]
        if SR:
            rnd = tl.rand(seed, tl.reshape(rows[:, None] * C + cols[None, :], (128, 4, 16)))
        else:
            rnd = y
        code = _e2m1_code(tl.minimum(tl.abs(y), 6.0), rnd, SR) | ((y < 0).to(tl.int32) << 3)
        lo_n, hi_n = tl.split(tl.reshape(code, (128, 32, 2)))
        pc = ct * 32 + tl.arange(0, 32)
        tl.store(P + rows[:, None] * (C // 2) + pc[None, :], (lo_n | (hi_n << 4)).to(tl.uint8), mask=rmask[:, None] & (pc[None, :] < C // 2))
        base = (tl.program_id(0) * CB + ct) * 512
        so = base + r32[:, None] * 16 + r4[:, None] * 4 + tl.arange(0, 4)[None, :]
        tl.store(S + so, s8, mask=rmask[:, None] & ((ct * 4 + tl.arange(0, 4))[None, :] < C // 16))


ROWS_V2 = dict(NT=4, num_warps=8)


def quantize_rows_v2(x, sr=False, NT=None, num_warps=None):
    """Same output as quantize(x, sr=sr) for x (R, C) contiguous bf16 with C % 64 == 0."""
    NT, num_warps = NT or ROWS_V2['NT'], num_warps or ROWS_V2['num_warps']
    R, C = x.shape
    assert x.is_contiguous() and C % 64 == 0
    dev = x.device
    amax = torch.linalg.vector_norm(x, ord=float('inf')).float().reshape(1)
    RB, CB = math.ceil(R / 128), math.ceil(C // 16 / 4)
    P = torch.empty(R, C // 2, device=dev, dtype=torch.uint8)
    S = torch.zeros(RB * CB * 512, device=dev, dtype=torch.float8_e4m3fn) if R % 128 else torch.empty(RB * CB * 512, device=dev, dtype=torch.float8_e4m3fn)
    seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if sr else 0
    grid = (RB, triton.cdiv(C // 64, NT))
    _quant_rows_v2[grid](x, R, C, P, S, amax, seed, CB, SR=sr, NT=NT, num_warps=num_warps)
    g = (amax / (REF.FP4_MAX * REF.E4M3_MAX)).clamp(min=1e-30)
    return P.view(torch.float4_e2m1fn_x2), S, g


# ---------------------------------------------------------------------------------------------------------------------
# EXPERIMENTAL, NOT USED (fails the bit-identity test; output wrong). Row quantisation v3: no reshape / split / transpose in registers (those forced layout conversions through shared
# memory). Each program covers 128 rows x 4 scale columns (= 64 values per row); block i (row r, scale column j) is read
# as its 8 even and 8 odd elements (low / high nibbles of the 8 output bytes), so amax, scale, rounding and packing are
# all elementwise on [512, 8] tiles; the 512 scales form one contiguous 512-byte block of the cuBLASLt layout.
@triton.jit(do_not_specialize=['seed'])
def _quant_rows_v3(X, R, C, P, S, AMAX, seed, CB, SR: tl.constexpr):
    i = tl.arange(0, 512)
    rr = tl.program_id(0) * 128 + i // 4                         # row
    jj = tl.program_id(1) * 4 + i % 4                            # scale column (16-value block)
    ok = (rr < R) & (jj < C // 16)
    t = tl.arange(0, 8)
    base = rr[:, None] * C + jj[:, None] * 16 + 2 * t[None, :]
    m2 = ok[:, None]
    xe = tl.load(X + base, mask=m2, other=0.0).to(tl.float32)
    xo = tl.load(X + base + 1, mask=m2, other=0.0).to(tl.float32)
    g = tl.maximum(tl.load(AMAX) / (6.0 * 448.0), 1e-30)
    am = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
    s8 = tl.minimum(am / (6.0 * g), 448.0).to(tl.float8e4nv)
    sf = tl.maximum(s8.to(tl.float32) * g, 1e-30)
    ye = xe / sf[:, None]; yo = xo / sf[:, None]
    if SR:
        re = tl.rand(seed, base); ro = tl.rand(seed, base + 1)
    else:
        re = ye; ro = yo
    ce = _e2m1_code(tl.minimum(tl.abs(ye), 6.0), re, SR) | ((ye < 0).to(tl.int32) << 3)
    co = _e2m1_code(tl.minimum(tl.abs(yo), 6.0), ro, SR) | ((yo < 0).to(tl.int32) << 3)
    tl.store(P + rr[:, None] * (C // 2) + jj[:, None] * 8 + t[None, :], (ce | (co << 4)).to(tl.uint8), mask=m2)
    so = (tl.program_id(0) * CB + tl.program_id(1)) * 512 + ((i // 4) % 32) * 16 + ((i // 4) // 32) * 4 + i % 4
    tl.store(S + so, s8, mask=ok)


ROWS_V3 = dict(num_warps=4)


def quantize_rows_v3(x, sr=False, num_warps=None):
    """Same output as quantize(x, sr=sr) (RTN bit-identical) for x (R, C) contiguous bf16 with C % 16 == 0."""
    num_warps = num_warps or ROWS_V3['num_warps']
    R, C = x.shape
    assert x.is_contiguous() and C % 16 == 0
    dev = x.device
    amax = torch.linalg.vector_norm(x, ord=float('inf')).float().reshape(1)
    RB, CB = math.ceil(R / 128), math.ceil(C // 16 / 4)
    P = torch.empty(R, C // 2, device=dev, dtype=torch.uint8)
    S = (torch.zeros if (R % 128 or (C // 16) % 4) else torch.empty)(RB * CB * 512, device=dev, dtype=torch.float8_e4m3fn)
    seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if sr else 0
    _quant_rows_v3[(RB, CB)](x, R, C, P, S, amax, seed, CB, SR=sr, num_warps=num_warps)
    g = (amax / (REF.FP4_MAX * REF.E4M3_MAX)).clamp(min=1e-30)
    return P.view(torch.float4_e2m1fn_x2), S, g
