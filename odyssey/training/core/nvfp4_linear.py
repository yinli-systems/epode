"""NVFP4 training GEMMs for dense linear layers on B300 (torch._scaled_mm, no Transformer Engine), opt-in per layer.

Recipe (NVIDIA, "Pretraining Large Language Models with NVFP4", 2025; 12B / 10T tokens matched FP8 downstream):
  * values e2m1 (FP4) with one e4m3 scale per 16 contiguous elements along the contraction dimension, plus one fp32
    scale per tensor (global amax / (6 * 448));
  * weights: 2D 16x16 blocks, so the weight seen by forward and by dgrad is the same quantised tensor;
  * wgrad (contraction over tokens): a 16-point random Hadamard transform on both operands (H orthonormal: it cancels in
    the product) spreads outliers before quantisation;
  * gradients (dY in dgrad and wgrad): stochastic rounding; activations and weights: round to nearest;
  * layers kept in BF16 by the caller: embedding, head, first and last blocks, router, attention softmax, experts (FP8).
Quantisation is plain torch ops (fusable by torch.compile inside the compiled blocks); the GEMM is cuBLASLt block-scaled FP4.

API:  y = nvfp4_linear(x, w)      x (..., K) bf16, w (N, K) bf16  ->  (..., N) bf16, autograd-aware
      install(selected_weight_ids) patches keyframe_train_take5_v4.lin for the selected weights only.
"""
import math

import torch

FP4_MAX, E4M3_MAX = 6.0, 448.0
_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MID = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
def _hadamard16_list():
    H = [[1.0]]
    for _ in range(4):
        H = [r + r for r in H] + [r + [-v for v in r] for r in H]
    import random
    rnd = random.Random(20261129); d = [rnd.choice((-1.0, 1.0)) for _ in range(16)]
    return [[H[i][j] / 4 * d[j] for j in range(16)] for i in range(16)]


_HLIST = _hadamard16_list()     # orthonormal 16x16 Hadamard with fixed random column signs (a constant for torch.compile)


def hadamard16(device):
    return torch.tensor(_HLIST, device=device)


def _codes(a, sr):
    """|value| (already divided by its scale, clamped to [0, 6]) -> e2m1 magnitude code 0..7."""
    if not sr:
        c = torch.zeros_like(a, dtype=torch.uint8)
        for m in _MID:                                   # round to nearest, ties away from zero
            c += (a >= m).to(torch.uint8)
        return c
    lo = torch.zeros_like(a, dtype=torch.uint8)
    for v in _GRID[1:]:
        lo += (a >= v).to(torch.uint8)                   # index of the largest grid value <= a
    grid = torch.tensor(_GRID, device=a.device)
    lo_v = grid[lo.long()]; hi = (lo + 1).clamp(max=7); hi_v = grid[hi.long()]
    p = ((a - lo_v) / (hi_v - lo_v).clamp(min=1e-12)).clamp(0, 1)
    return torch.where(torch.rand_like(a) < p, hi, lo)


def quantize(x, sr=False, two_d=False, rht=False):
    """x (R, C) -> (packed float4_e2m1fn_x2 (R, C/2), block scales e4m3 (R, C/16), global fp32 scale).
    two_d: one scale per 16x16 tile (R % 16 == 0). rht: rows are transformed by the 16-point Hadamard per block first."""
    R, C = x.shape
    xf = x.float()
    if rht:
        xf = (xf.view(R, C // 16, 16) @ hadamard16(x.device)).view(R, C)
    g = (xf.abs().amax() / (FP4_MAX * E4M3_MAX)).clamp(min=1e-30)
    if two_d:
        bam = xf.view(R // 16, 16, C // 16, 16).abs().amax(dim=(1, 3)).repeat_interleave(16, dim=0)
    else:
        bam = xf.view(R, C // 16, 16).abs().amax(-1)
    s = (bam / (FP4_MAX * g)).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    y = xf.view(R, C // 16, 16) / (s.float() * g).clamp(min=1e-30)[..., None]
    code = _codes(y.abs().clamp(max=FP4_MAX), sr) | ((y < 0).to(torch.uint8) << 3)
    code = code.view(R, C)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return packed.contiguous().view(torch.float4_e2m1fn_x2), s, g


def dequantize(packed, s, g):
    """Reference inverse of quantize (tests)."""
    u = packed.view(torch.uint8)
    codes = torch.stack([u & 0xF, u >> 4], -1).reshape(u.size(0), -1)
    grid = torch.tensor(_GRID, device=u.device)
    v = grid[(codes & 7).long()] * torch.where((codes & 8) > 0, -1.0, 1.0)
    return (v.view(v.size(0), -1, 16) * (s.float() * g)[..., None]).view(v.size(0), -1)


def to_blocked(s):
    """(rows, cols) e4m3 scales -> cuBLASLt block-scaling layout (128 x 4 tiles, 32x16 swizzle), flattened."""
    rows, cols = s.shape
    rb, cb = math.ceil(rows / 128), math.ceil(cols / 4)
    if (rows, cols) != (rb * 128, cb * 4):
        p = torch.zeros(rb * 128, cb * 4, device=s.device, dtype=s.dtype); p[:rows, :cols] = s; s = p
    blocks = s.view(rb, 128, cb, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def gemm(a, b):
    """a, b: quantize() outputs with the same contraction length; returns a @ b^T in bf16."""
    (pa, sa, ga), (pb, sb, gb) = a, b
    out = torch._scaled_mm(pa, pb.t(), to_blocked(sa), to_blocked(sb), out_dtype=torch.bfloat16)
    return out * (ga * gb).to(out.dtype)


class _NVFP4Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):                     # x (M, K) bf16, w (N, K) bf16
        ctx.save_for_backward(x, w)
        return gemm(quantize(x), quantize(w, two_d=True))

    @staticmethod
    def backward(ctx, dy):                      # dy (M, N)
        x, w = ctx.saved_tensors
        dy = dy.contiguous()
        dx = gemm(quantize(dy, sr=True), quantize(w.t().contiguous(), two_d=True))              # (M, K), contraction N
        dw = gemm(quantize(dy.t().contiguous(), sr=True, rht=True), quantize(x.t().contiguous(), rht=True))   # (N, K), contraction M
        return dx, dw


def nvfp4_linear(x, w):
    shp = x.shape
    return _NVFP4Linear.apply(x.reshape(-1, shp[-1]).bfloat16(), w.bfloat16()).view(*shp[:-1], w.size(0))


def install(K, selected):
    """Patch K.lin: weights whose id() is in `selected` use NVFP4, every other call is unchanged."""
    orig = K.lin

    def lin(x, w):
        if id(w) in selected:
            return nvfp4_linear(x, w)
        return orig(x, w)
    K.lin = lin
    return orig
