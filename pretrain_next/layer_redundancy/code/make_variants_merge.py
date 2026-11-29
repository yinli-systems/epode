#!/usr/bin/env python3
"""Merge variants (phase 2c, no training): adjacent layer pairs / triples replaced by ONE block built from both
(lr_merge: avg with experts matched by routing co-selection, avg with experts matched by weights + hidden units aligned,
LaCo RDSC), compared with simply dropping one of them (same parameter count) -- those drops are in the single-layer list."""
import json, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'variants')
V = []
for pair in ([20, 21], [19, 20], [18, 19], [21, 22], [4, 5], [2, 3], [12, 13]):
    tag = f'{pair[0]}_{pair[1]}'
    V.append(dict(name=f'merge_avg_route_{tag}', spec=dict(merge=[dict(layers=pair, how='avg', match='route')])))
    V.append(dict(name=f'merge_avg_align_{tag}', spec=dict(merge=[dict(layers=pair, how='avg', match='weight', align_hidden=True)])))
    V.append(dict(name=f'merge_laco_{tag}', spec=dict(merge=[dict(layers=pair, how='laco', match='route')])))
for tri in ([19, 20, 21], [18, 19, 20, 21]):
    tag = '_'.join(map(str, tri))
    V.append(dict(name=f'merge_avg_align_{tag}', spec=dict(merge=[dict(layers=tri, how='avg', match='weight', align_hidden=True)])))
    V.append(dict(name=f'merge_laco_{tag}', spec=dict(merge=[dict(layers=tri, how='laco', match='route')])))
for i in range(0, len(V), 9):
    json.dump(V[i:i + 9], open(f'{D}/merge_{i // 9:02d}.json', 'w'), indent=0)
print(len(V), 'merge variants')
