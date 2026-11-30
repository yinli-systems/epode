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
  * gmm_fwd: varlen-M grouped GEMM, cu_seqlens_m = 128 * searchsorted(tile_e, 0..E) (device-side, NO host sync;
    v1 used torch.bincount, which synchronises), cached per tile_e tensor object; the QuACK launch plan is built once
    per (geometry, M, N, K, E) through the full EpiMod.gemm entry and replayed with run_gemm_epi_plan (no per-call
    key hashing / validation). EPIC_QUACK_FAST_PLAN=0 restores the per-call full entry.
    Every expert owns >= 1 tile (moe_forward pads counts with clamp(min=TILE)), so the boundaries are exactly the
    padded expert offsets.
  * Q.row_column_scale is looked up at call time: tilemap_adapter.GeometryOnly temporarily replaces it to change
    only the CTA geometry (tile_M, tile_N, cluster_M, cluster_N, is_dynamic_persistent).
Default geometry = tilemap_contract BASE 'B' = (128, 256, 1, 1, persistent, not dynamic) = EPIC_QUACK_TILE=1cta_128x256.
"""
import os
import weakref

import torch
from quack.gemm_runtime.host import run_gemm_epi_plan
from quack.epilogue import gemm_epilogue
from quack.rounding import RoundingMode

RN = RoundingMode.RN
TILE = 128
_FAST = os.environ.get('EPIC_QUACK_FAST_PLAN', '1') == '1'
DEFAULT_TILE = os.environ.get('EPIC_QUACK_TILE', '1cta_128x256')
if DEFAULT_TILE != '1cta_128x256':
    raise RuntimeError('unsupported_EPIC_QUACK_TILE:' + DEFAULT_TILE)


@gemm_epilogue()
def row_column_scale(acc, sa, sb):
    return {"D": acc * sa * sb}


_CU = {}                               # id(tile_e) -> (weakref(tile_e), version, E, cu_seqlens)
_PLANS = {}                            # (geometry, M, N, K, E, device) -> GemmEpiPlan (built through the wrapper)


def cu_seqlens_from_tiles(tile_e, E):
    """Sync-free: cu[e] = 128 * (number of tiles of experts < e) = 128 * searchsorted(tile_e, e) (tile_e is sorted)."""
    hit = _CU.get(id(tile_e))
    if hit is not None and hit[0]() is tile_e and hit[1] == tile_e._version and hit[2] == E:
        return hit[3]
    q = torch.arange(E + 1, device=tile_e.device, dtype=tile_e.dtype)
    cu = (torch.searchsorted(tile_e.contiguous(), q, right=False).to(torch.int32) * TILE).contiguous()
    if len(_CU) > 64:                    # drop entries whose tile_e died
        for k in [k for k, v in _CU.items() if v[0]() is None]:
            del _CU[k]
    _CU[id(tile_e)] = (weakref.ref(tile_e), tile_e._version, E, cu)
    return cu


_BASE_GEOMETRY = (128, 256, 1, 1, False)


def gmm_fwd(aq, sa, bq, sb, tile_e):
    M, K = aq.shape
    E, N, K2 = bq.shape
    if K2 != K or M % TILE or aq.dtype != torch.float8_e4m3fn or bq.dtype != torch.float8_e4m3fn:
        raise RuntimeError('quack_rowscale_bad_operands')
    if sa.dtype != torch.float32 or sb.dtype != torch.float32 or tuple(sb.shape) != (E, N) or sa.numel() != M:
        raise RuntimeError('quack_rowscale_bad_scales')
    aq, bq = aq.contiguous(), bq.contiguous()
    out = torch.empty((M, N), device=aq.device, dtype=torch.bfloat16)
    cu = cu_seqlens_from_tiles(tile_e, E)
    epi_args = dict(sa=sa.contiguous().view(M), sb=sb.contiguous())
    epi = globals()['row_column_scale']          # GeometryOnly may have replaced it
    geo = _geometry_of(epi)
    pk = (geo, M, N, K, E, aq.device)
    plan = _PLANS.get(pk)
    if plan is None or not _FAST:
        # cold (or fast path disabled): the full QuACK entry, through the wrapper; compile + validation happen here
        plan = epi.gemm(aq, bq, out, C=None, epi_args=epi_args,
                        tile_M=128, tile_N=256, cluster_M=1, cluster_N=1,
                        persistent=True, is_dynamic_persistent=False, split_k=1, rounding_mode=RN,
                        b_kn=False, SFA=None, SFB=None, A_idx=None, swap_ab=False, add_to_output=False,
                        transform_a=None, transform_sf=None, cu_seqlens_m=cu)
        _PLANS[pk] = plan
        return out
    # warm: the cached plan of this exact metadata + geometry; only pointers change (no host decisions, no sync)
    if hasattr(epi, 'calls'):
        epi.calls += 1
    run_gemm_epi_plan(plan, aq, bq, out, None, epi_args, cu_seqlens_m=cu)
    return out


def _geometry_of(epi):
    name = getattr(epi, 'name', None)
    if name is None:
        return _BASE_GEOMETRY
    import tilemap_contract
    return tuple(tilemap_contract.CONFIGS[name])
