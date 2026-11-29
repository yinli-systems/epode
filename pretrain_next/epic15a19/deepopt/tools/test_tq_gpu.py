#!/usr/bin/env python3
"""deepopt: frozen fused transpose+row-FP8 quant (transpose_quant_v1) vs the path C uses today
(w.transpose(1,2).contiguous() + fp8_grouped.quant_rows), C expert shapes, bit-exact payload and scales; timing both tiles."""
import json, sys, importlib.util
import torch
sys.path[:0] = ['/opt/b300-deepopt-20261120-0830/releases/final24_v3/kern', '/opt/b300-deepopt-20261120-0830/releases/final24_v3']
from fp8_grouped import quant_rows
spec = importlib.util.spec_from_file_location('tq', '/opt/pretrain_next/epic_transpose_quant_20261129/transpose_quant_v1.py')
TQ = importlib.util.module_from_spec(spec); spec.loader.exec_module(TQ)
res = {}
def tm(fn, n=10):
    for _ in range(3): fn()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    ts.sort(); return round(ts[len(ts) // 2], 3)
for shp in ((80, 1536, 3072), (80, 3072, 768)):
    e, o, i = shp
    w = (torch.randn(shp, device='cuda') * 0.02).bfloat16()
    w[3, :, 5] = 0                              # an all-zero output row (floor path)
    w[7, 11, 13] = 3.0                          # an outlier
    def unfused():
        wt = w.transpose(1, 2).contiguous(); return quant_rows(wt.reshape(e * i, o))
    a, sa = unfused()
    r = dict(unfused_ms=tm(unfused))
    for tile in TQ.TILES:
        b, sb = TQ.quant_transpose(w, tile=tile)
        r[tile] = dict(payload_bit_exact=bool(torch.equal(a.view(torch.uint8).view(e, i, o), b.view(torch.uint8))),
                       scales_bit_exact=bool(torch.equal(sa.view(e, i), sb)), ms=tm(lambda: TQ.quant_transpose(w, tile=tile)))
    res[str(shp)] = r
print(json.dumps(res, indent=1))
