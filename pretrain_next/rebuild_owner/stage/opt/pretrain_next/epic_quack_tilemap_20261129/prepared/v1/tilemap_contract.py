"""REBUILT 2026-11-30 (original lost). Geometry table of the QuACK row-FP8 tile-map study.

Values are the ones recorded by the original study in every tilemap result file
(epic15a19/results/tilemap_c/bench_micro{8,12}.json "configs", deepopt/extreme_copy/results/tilemap_c_m14.json):
    name -> (tile_M, tile_N, cluster_M, cluster_N, is_dynamic_persistent)
A geometry only changes how output tiles are scheduled onto CTAs; per output element the K loop, the FP8 MMA,
the FP32 accumulator and the epilogue expression are the same (acceptance: bit-identical to the Triton path).
"""
CONFIGS = {
    'B': (128, 256, 1, 1, False),
    'N128': (128, 128, 1, 1, False),
    'M256N256': (256, 256, 2, 1, False),
    'M256N128': (256, 128, 2, 1, False),
    'CLC_B': (128, 256, 1, 1, True),
}
BASE = 'B'
FIELDS = ('tile_M', 'tile_N', 'cluster_M', 'cluster_N', 'is_dynamic_persistent')


def geometry(name):
    g = CONFIGS[name]
    return dict(zip(FIELDS, g))
