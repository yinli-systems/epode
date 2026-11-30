"""REBUILT 2026-11-30 (original lost in the /opt wipe). QuACK row-FP8 adapter for the routed-expert GEMMs.

Same contract as fp8_grouped.gmm_fwd (the Triton production path), which it must reproduce BIT FOR BIT
(original acceptance: every geometry vs_triton_max_abs == 0.0, results/tilemap_c/bench_micro{8,12}.json):
    C[m, n] = bf16_rn( (sum_k A[m, k] * B[e(m), n, k]) * sa[m] * sb[e(m), n] )
    aq (M, K) float8_e4m3fn, sa (M,) fp32, bq (E, N, K) float8_e4m3fn, sb (E, N) fp32, tile_e (M/128,) int32
FP8 x FP8 -> FP32 accumulation on the tensor cores (tcgen05, K ascending, no split-K), epilogue multiplies the FP32
accumulator by the row scale and then by the column scale (left to right, same as the Triton expression
`acc * sa[:, None] * sb[None, :]`), one round-to-nearest BF16 store. Every expert group is padded to a multiple of
128 rows (TILE), padding rows of A are zero -> padding rows of C are exactly zero.

Implementation on quack-kernels (pinned 0.6.5, same version as the generic /opt/te-venv) :
  * row_column_scale: an EpiMod (quack.epilogue.gemm_epilogue) fn(acc, sa, sb) -> acc * sa * sb;
    under varlen_m `sa` (total_m,) is a column-broadcast operand, `sb` (E, N) a row-broadcast operand per batch.
  * gmm_fwd: varlen-M grouped GEMM, cu_seqlens_m = 128 * cumsum(bincount(tile_e)) (device-side, no host sync).
    Every expert owns >= 1 tile (moe_forward pads counts with clamp(min=TILE)), so the boundaries are exactly the
    padded expert offsets.
  * Q.row_column_scale is looked up at call time: tilemap_adapter.GeometryOnly temporarily replaces it to change
    only the CTA geometry (tile_M, tile_N, cluster_M, cluster_N, is_dynamic_persistent).
Default geometry = tilemap_contract BASE 'B' = (128, 256, 1, 1, persistent, not dynamic) = EPIC_QUACK_TILE=1cta_128x256.
"""
import os

import torch
from quack.epilogue import gemm_epilogue
from quack.rounding import RoundingMode

RN = RoundingMode.RN
TILE = 128
DEFAULT_TILE = os.environ.get('EPIC_QUACK_TILE', '1cta_128x256')
if DEFAULT_TILE != '1cta_128x256':
    raise RuntimeError('unsupported_EPIC_QUACK_TILE:' + DEFAULT_TILE)


@gemm_epilogue()
def row_column_scale(acc, sa, sb):
    return {"D": acc * sa * sb}


def cu_seqlens_from_tiles(tile_e, E):
    cnt = torch.bincount(tile_e.to(torch.int64), minlength=E)[:E]
    cu = torch.zeros(E + 1, dtype=torch.int32, device=tile_e.device)
    cu[1:] = torch.cumsum(cnt, 0).to(torch.int32) * TILE
    return cu


def gmm_fwd(aq, sa, bq, sb, tile_e):
    M, K = aq.shape
    E, N, K2 = bq.shape
    if K2 != K or M % TILE or aq.dtype != torch.float8_e4m3fn or bq.dtype != torch.float8_e4m3fn:
        raise RuntimeError('quack_rowscale_bad_operands')
    if sa.dtype != torch.float32 or sb.dtype != torch.float32 or tuple(sb.shape) != (E, N) or sa.numel() != M:
        raise RuntimeError('quack_rowscale_bad_scales')
    out = torch.empty((M, N), device=aq.device, dtype=torch.bfloat16)
    cu = cu_seqlens_from_tiles(tile_e, E)
    row_column_scale_now = globals()['row_column_scale']          # GeometryOnly may have replaced it
    row_column_scale_now.gemm(
        aq.contiguous(), bq.contiguous(), out, C=None,
        epi_args=dict(sa=sa.contiguous().view(M), sb=sb.contiguous()),
        tile_M=128, tile_N=256, cluster_M=1, cluster_N=1,
        persistent=True, is_dynamic_persistent=False, split_k=1, rounding_mode=RN,
        b_kn=False, SFA=None, SFB=None, A_idx=None, swap_ab=False, add_to_output=False,
        transform_a=None, transform_sf=None, cu_seqlens_m=cu)
    return out
