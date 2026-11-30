"""REBUILT 2026-11-30 (original lost). Study adapter: exposes the frozen QuACK row-FP8 module (Q) and the geometry
table (C), and GeometryOnly, a wrapper around Q.row_column_scale whose .gemm() changes ONLY the five geometry
keyword arguments (tile_M, tile_N, cluster_M, cluster_N, is_dynamic_persistent) and forwards every positional
argument and every other keyword argument by identity (behaviour pinned by orig/test_cpu_owner.py).
"""
import quack_rowscale as Q
import tilemap_contract as C


class GeometryOnly:
    __slots__ = ('name', 'original', 'calls')

    def __init__(self, name, original):
        if name not in C.CONFIGS:
            raise RuntimeError('unknown_geometry:' + str(name))
        self.name, self.original, self.calls = name, original, 0

    def gemm(self, *args, **kwargs):
        kw = dict(kwargs)
        kw.update(C.geometry(self.name))
        self.calls += 1
        return self.original.gemm(*args, **kw)

    def __getattr__(self, item):          # anything else (e.g. plan/semantic_key) is the original's
        return getattr(self.original, item)
