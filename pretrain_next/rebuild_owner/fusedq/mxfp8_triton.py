"""Triton MXFP8 (E4M3 data, E8M0 scale per 32 elements) quantization reproducing Transformer Engine 2.21 bit for bit.
TE rule (common/util/ptx_arch_spec.cuh float_to_e8m0, cast/mxfp8/specialized/cast_rowwise.cuh, util/ptx.cuh mul_cvt_4x):
  amax  = max |x| over the 32-element block (BF16, exact)
  e     = E8M0 of amax * fp32(1/448), rounded UP to a power of two (cvt.rp.satfinite.ue8m0), 0 for amax == 0
  rcp   = 2^(127 - e) (e == 254 -> 2^-127), data = cvt.rn.satfinite.e4m3(x * rcp)   (product exact: power of two)
Layouts (TE compact, with_gemm_swizzled_scales=False): rowwise data (M,K), scale (M, K/32); columnwise data (M,K)
(same element order) with scale (M/32, K). Scale tensors are uint8 holding the biased exponent."""
import torch
import triton
import triton.language as tl

MAX_NORM_RCP = 1.0 / 448.0


@triton.jit
def _e8m0(amax):
    v = amax * (1.0 / 448.0)
    bits = v.to(tl.uint32, bitcast=True)
    e = (bits >> 23) & 0xFF
    m = bits & 0x7FFFFF
    up = (m > 0) & (e != 0xFE) & ~((e == 0) & (m <= 0x400000))
    e = tl.where(up, e + 1, e)
    return e


@triton.jit
def _rcp_from_e8m0(e):
    bits = tl.where(e == 254, 0x00400000, (254 - e) << 23).to(tl.uint32)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _quant_rowwise(X, Q, S, M, K: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = r < M
    for k0 in tl.static_range(0, K, BK):
        c = k0 + tl.arange(0, BK)
        x = tl.load(X + r[:, None].to(tl.int64) * K + c[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        xb = tl.reshape(x, (BR, BK // 32, 32))
        amax = tl.max(tl.abs(xb), axis=2)
        e = _e8m0(amax)
        q = (xb * _rcp_from_e8m0(e)[:, :, None]).to(tl.float8e4nv)
        tl.store(Q + r[:, None].to(tl.int64) * K + c[None, :], tl.reshape(q, (BR, BK)), mask=rm[:, None])
        sc = k0 // 32 + tl.arange(0, BK // 32)
        tl.store(S + r[:, None].to(tl.int64) * (K // 32) + sc[None, :], e.to(tl.uint8), mask=rm[:, None])


@triton.jit
def _quant_colwise(X, Q, S, M, K: tl.constexpr, BC: tl.constexpr):
    rb = tl.program_id(0)                       # one 32-row block
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    r = rb * 32 + tl.arange(0, 32)
    rm = r < M
    x = tl.load(X + r[:, None].to(tl.int64) * K + c[None, :], mask=rm[:, None], other=0.).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    e = _e8m0(amax)
    q = (x * _rcp_from_e8m0(e)[None, :]).to(tl.float8e4nv)
    tl.store(Q + r[:, None].to(tl.int64) * K + c[None, :], q, mask=rm[:, None])
    tl.store(S + rb.to(tl.int64) * K + c, e.to(tl.uint8))


def quantize(x, rowwise=True, columnwise=False, BR=4, BK=None, BC=256):
    M, K = x.shape
    BK = BK or (1024 if K % 1024 == 0 else 512)
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and K % BK == 0 and K % BC == 0 and M % 32 == 0
    out = {}
    if rowwise:
        q = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn); s = torch.empty((M, K // 32), device=x.device, dtype=torch.uint8)
        _quant_rowwise[(triton.cdiv(M, BR),)](x, q, s, M, K=K, BR=BR, BK=BK, num_warps=4)
        out['row'] = (q, s)
    if columnwise:
        q = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn); s = torch.empty((M // 32, K), device=x.device, dtype=torch.uint8)
        _quant_colwise[(M // 32, K // BC)](x, q, s, M, K=K, BC=BC, num_warps=4)
        out['col'] = (q, s)
    return out
