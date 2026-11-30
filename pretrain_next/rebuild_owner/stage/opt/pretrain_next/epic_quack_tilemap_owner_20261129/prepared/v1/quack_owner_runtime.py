"""REBUILT 2026-11-30 (original lost). Owner runtime that sends selected routed-expert forward/dgrad GEMMs to the
QuACK row-FP8 adapter (quack_rowscale) with a measured per-shape geometry; everything else is inherited unchanged
from exact_transpose_runtime.ExactTransposeRuntime (owner_cache v4 lifecycle, two-direction quantisation, DeepGEMM
BF16 wgrad, fused backward recompute).

Behaviour is the one pinned by orig/test_cpu_owner.py:
  * load() wraps the original moe_fp8 module in _GemmModuleView once (idempotent; proxy identity is checked);
    quant_rows / gather_quant / gather_bf16 / swiglu_quant / combine_rows and every other attribute are the original's.
  * _GemmModuleView.gmm_fwd: key 'M,N,K,E'. Unknown key -> original.gmm_fwd (COUNTS['fallback'] += 1).
    Selected key -> Q.row_column_scale = GeometryOnly(config, _ORIGINAL_EPI), Q.gmm_fwd(...), always restored in
    finally; the geometry wrapper must have been called exactly once, else 'selected_geometry_was_not_actually_called_once';
    nested / foreign epilogue -> 'nested_concurrent_or_foreign_epilogue' before any kernel.
  * at exit, if any selected shape ran, the counters go to $EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR/rank<R>.json (open 'x').
"""
import atexit, json, os
from pathlib import Path

import exact_transpose_runtime as ETR
import tilemap_adapter as T
import tilemap_owner_contract as C

Q = T.Q
_ORIGINAL_EPI = Q.row_column_scale
SELECTED_MAP = dict(C.EXPECTED_MAP)
PROOF = C.verify()
COUNTS = {'selected': 0, 'fallback': 0, 'actual_geometry': {}, 'shapes': {}}


def _key(aq, bq):
    if getattr(aq, 'ndim', 0) == 2 and getattr(bq, 'ndim', 0) == 3:
        return f'{aq.shape[0]},{bq.shape[1]},{bq.shape[2]},{bq.shape[0]}'
    return None


def is_verified_shape(aq, bq):
    return _key(aq, bq) in SELECTED_MAP


class _GemmModuleView:
    __slots__ = ('original', 'busy')

    def __init__(self, original):
        object.__setattr__(self, 'original', original)
        object.__setattr__(self, 'busy', False)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, 'original'), name)

    def gmm_fwd(self, aq, sa, bq, sb, tile_e):
        key = _key(aq, bq)
        cfg = SELECTED_MAP.get(key)
        if cfg is None:
            COUNTS['fallback'] += 1
            return self.original.gmm_fwd(aq, sa, bq, sb, tile_e)
        if self.busy or Q.row_column_scale is not _ORIGINAL_EPI:
            raise RuntimeError('nested_concurrent_or_foreign_epilogue')
        self.busy = True
        geo = T.GeometryOnly(cfg, _ORIGINAL_EPI)
        try:
            Q.row_column_scale = geo
            out = Q.gmm_fwd(aq, sa, bq, sb, tile_e)
            if geo.calls != 1:
                raise RuntimeError('selected_geometry_was_not_actually_called_once')
        finally:
            Q.row_column_scale = _ORIGINAL_EPI
            self.busy = False
        COUNTS['selected'] += 1
        COUNTS['shapes'][key] = COUNTS['shapes'].get(key, 0) + 1
        g = COUNTS['actual_geometry'].setdefault(key, dict(config=cfg, calls=0))
        g['calls'] += 1
        return out


class QuackOwnerRuntime(ETR.ExactTransposeRuntime):
    def load(self):
        ETR.ExactTransposeRuntime.load(self)
        if not hasattr(self, '_quack_view'):
            if isinstance(self.M, _GemmModuleView):
                raise RuntimeError('unexpected_preexisting_owner_proxy')
            self._quack_view = _GemmModuleView(self.M)
            self.M = self._quack_view
        elif self.M is not self._quack_view:
            raise RuntimeError('owner_runtime_proxy_identity_changed')


def _emit():
    d = os.environ.get('EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR', '')
    if not d or COUNTS['selected'] == 0:
        return
    rec = dict(selected_map=SELECTED_MAP, selected=COUNTS['selected'], fallback=COUNTS['fallback'],
               shapes=COUNTS['shapes'], actual_geometry=COUNTS['actual_geometry'], rebuilt=True)
    with open(Path(d) / f"rank{int(os.environ.get('RANK', '0'))}.json", 'x') as f:
        json.dump(rec, f, indent=1)


atexit.register(_emit)
