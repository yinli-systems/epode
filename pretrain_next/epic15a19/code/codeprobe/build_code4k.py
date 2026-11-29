#!/usr/bin/env python3
"""epic15a19: a larger code correct-vs-corrupted probe for the C code-regression check.
Same generator as evalsci valsuite (vs_probes.code_pair_items, 12 templates, fresh names, corrupted bodies that FAIL the tests by
execution), new seed, 4000 items, minus any prompt+good identical to the original 800 in suite_v1. Writes a suite dir that reuses
suite_v1's manifest and code_functions by symlink (evalsci is read-only for this line). usage: build_code4k.py OUT_DIR [N]"""
import json, os, random, sys
sys.path.insert(0, '/opt/pretrain_next/evalsci/valsuite')
import vs_probes as P
SRC = '/opt/pretrain_next/evalsci/valsuite/suite_v1'
out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4000
os.makedirs(f'{out}/probes', exist_ok=True)
old = {(json.loads(l)['prompt'], json.loads(l)['good']) for l in open(f'{SRC}/probes/code_pairs.jsonl')}
items = [it for it in P.code_pair_items(random.Random(20261129 + 4000), n + 200) if (it['prompt'], it['good']) not in old][:n]
with open(f'{out}/probes/code_pairs.jsonl', 'w') as f:
    for i, it in enumerate(items):
        it['id'] = f'c4k{i:05d}'; f.write(json.dumps(it) + '\n')
for name in ('manifest.json',):
    if not os.path.exists(f'{out}/{name}'): os.symlink(f'{SRC}/{name}', f'{out}/{name}')
if not os.path.exists(f'{out}/probes/code_functions.jsonl'): os.symlink(f'{SRC}/probes/code_functions.jsonl', f'{out}/probes/code_functions.jsonl')
from collections import Counter
print(json.dumps(dict(n=len(items), templates=Counter(it['template'] for it in items), overlap_removed=sum(1 for _ in old) and None)))
