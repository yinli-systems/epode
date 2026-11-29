"""epic15a19: owner runtime with a measured tile map for candidate C's expert GEMMs (E=80, exp_ff=768, top-2, d=3072).

Wraps the frozen quack_owner_runtime (unchanged; its own E=44 map and fallback still apply to other shapes).
For keys in the C map (results/tilemap_c/SELECTED_MAP_C.json, produced by tilemap_c/bench_c_tilemap.py, numerics-gated
per key against an FP32 dequantised reference and the Triton path) the frozen QuACK row-FP8 adapter quack_rowscale.gmm_fwd
is called, with the frozen tilemap_adapter.GeometryOnly override when the selected config is not the 1CTA default.
Math is the same as the Triton path: E4M3 payload and FP32 row/column scales from the same quantisers, FP32 accumulation,
one BF16 store; BF16 (DeepGEMM) wgrad and the cache lifecycle are untouched. A key mapped to 'triton' keeps moe_fp8.gmm_fwd.
Enabled only when EPIC15A19_C_TILEMAP names the map file (train_owner_generic.py); otherwise the original runtime is used.
"""
from __future__ import annotations
import atexit, json, os
from pathlib import Path
import torch
import quack_owner_runtime as QOR

Q, T = QOR.Q, QOR.T
MAP_PATH = os.environ.get('EPIC15A19_C_TILEMAP', '')
C_MAP = json.loads(Path(MAP_PATH).read_text())['selected_map'] if MAP_PATH else {}
for _k, _v in C_MAP.items():
    if _v not in ('triton',) and _v not in T.C.CONFIGS:
        raise RuntimeError('unknown_config_in_C_map:' + _k + ':' + _v)
COUNTS = {'quack': {}, 'triton_kept': {}, 'other': 0}


class _CView(QOR._GemmModuleView):
    __slots__ = ()

    def gmm_fwd(self, aq, sa, bq, sb, tile_e):
        key = f'{aq.shape[0]},{bq.shape[1]},{bq.shape[2]},{bq.shape[0]}' if aq.ndim == 2 and bq.ndim == 3 else None
        cfg = C_MAP.get(key)
        if cfg is None:
            COUNTS['other'] += 1
            return super().gmm_fwd(aq, sa, bq, sb, tile_e)
        if cfg == 'triton':
            COUNTS['triton_kept'][key] = COUNTS['triton_kept'].get(key, 0) + 1
            return self.original.gmm_fwd(aq, sa, bq, sb, tile_e)
        if self.busy or Q.row_column_scale is not QOR._ORIGINAL_EPI:
            raise RuntimeError('nested_concurrent_or_foreign_epilogue')
        self.busy = True
        try:
            if cfg != T.C.BASE:
                Q.row_column_scale = T.GeometryOnly(cfg, QOR._ORIGINAL_EPI)
            out = Q.gmm_fwd(aq, sa, bq, sb, tile_e)
        finally:
            Q.row_column_scale = QOR._ORIGINAL_EPI
            self.busy = False
        COUNTS['quack'][key] = COUNTS['quack'].get(key, 0) + 1
        return out


DEEPOPT_TQ = os.environ.get('DEEPOPT_FUSED_TQ') == '1'          # deepopt: fused transpose + row-FP8 quant for C's expert shapes
DEEPOPT_TQ_TILE = os.environ.get('DEEPOPT_FUSED_TQ_TILE', 'i32_o256_w8')
TQ_COUNTS = {}


class QuackCRuntime(QOR.QuackOwnerRuntime):
    def _transpose_pair(self, w, e, o, i):
        # deepopt: the frozen exact transpose+quant kernel (epic_transpose_quant transpose_quant_v1, loaded hash-checked by
        # exact_transpose_runtime) for any contiguous BF16 [E,O,I] weight instead of transpose().contiguous() + quant_rows.
        # Per output row: same amax (a max, order independent), same floor / division / E4M3 cast -> bit-identical payload
        # and scales (tools/test_tq_gpu.py checks C's two shapes).
        if DEEPOPT_TQ and w.dtype == torch.bfloat16 and w.is_contiguous() and w.ndim == 3:
            TQ_COUNTS[tuple(w.shape)] = TQ_COUNTS.get(tuple(w.shape), 0) + 1
            return QOR.ETR._get_transpose_module().quant_transpose(w, tile=DEEPOPT_TQ_TILE)
        return super()._transpose_pair(w, e, o, i)

    def load(self):
        QOR.ETR.ExactTransposeRuntime.load(self)
        if not hasattr(self, '_quack_view'):
            if isinstance(self.M, QOR._GemmModuleView):
                raise RuntimeError('unexpected_preexisting_owner_proxy')
            self._quack_view = _CView(self.M)
            self.M = self._quack_view
        elif self.M is not self._quack_view:
            raise RuntimeError('owner_runtime_proxy_identity_changed')


def _emit():
    if os.getenv('CUDA_VISIBLE_DEVICES') == '' or not MAP_PATH:
        return
    print(json.dumps(dict(event='epic15a19_C_tilemap_summary', rank=int(os.getenv('RANK', '0')), map=MAP_PATH,
                          selected_map=C_MAP, **COUNTS, deepopt_fused_tq={str(k): v for k, v in TQ_COUNTS.items()})), flush=True)


atexit.register(_emit)
