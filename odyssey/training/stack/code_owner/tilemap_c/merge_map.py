#!/usr/bin/env python3
"""epic15a19: merge the per-micro bench results into results/tilemap_c/SELECTED_MAP_C.json (only numerics-passed, speed-gated keys;
'triton' = keep the current path). usage: merge_map.py bench_micro12.json bench_micro8.json OUT"""
import json, sys
m, src = {}, {}
for p in sys.argv[1:-1]:
    d = json.load(open(p))
    for role, r in d['roles'].items():
        m[r['key']] = r['selected']; src[r['key']] = dict(role=role, micro=d['micro'], selected=r['selected'],
            speedup=(r['timing'].get(r['selected'], {}).get('speedup_event_median') if r['selected'] != 'triton' else 1.0))
json.dump(dict(schema='epic15a19_C_tilemap.v1', selected_map=m, provenance=src, sources=sys.argv[1:-1]), open(sys.argv[-1], 'w'), indent=1)
print(json.dumps(src, indent=1))
