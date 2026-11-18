#!/usr/bin/env python3
"""nemohq40: Nemotron-CC-v2.1 "High-Quality" (organic English web text, NVIDIA quality label high; allowed by the user
2026-11-15 under the NVIDIA Data Agreement) for the continued pretraining of Saga 7B (stable3). Goal: the general-web
share behind HellaSwag / PIQA / WinoGrande / BoolQ, the weakest avg8 tasks.
Per parquet file -> one set nemohq40_pNN: drop chat / think markup and template-like docs, length 400..60,000 chars,
English only; then m39lib.finalize: exact dedup, decon39 (13-gram against every scored test set, decoded text),
tokenization (bpe65536), two text-hash halves. Output to local disk /opt/data40/out/w{0,1}/<set>/part_0000.u16 + MD5SUMS.
usage: build_nemohq.py <part index> [max rows]
"""
import ast, collections, json, os, re, sys
sys.path.insert(0, '/opt/t18/weak')
import m39lib
m39lib.OUT = '/opt/data40/out'
import pyarrow.parquet as pq
part = int(sys.argv[1]); cap = int(sys.argv[2]) if len(sys.argv) > 2 else 0
p = f'/opt/data40/nemo_hq/raw/High-Quality/part_{part:06d}.parquet'
BAD = re.compile(r'<think>|</think>|^\s*(User|Assistant|System|Human)\s*:|<\|im_|<\|end', re.M)
c = collections.Counter(); docs = []
f = pq.ParquetFile(p)
for g in range(f.num_row_groups):
    for r in f.read_row_group(g, columns=['text', 'metadata']).to_pylist():
        c['in'] += 1
        t = r['text'] or ''
        md = r['metadata'] if isinstance(r['metadata'], dict) else ast.literal_eval(r['metadata'] or '{}')
        if md.get('language', 'eng') != 'eng': c['drop_lang'] += 1; continue
        if not 400 <= len(t) <= 60000: c['drop_len'] += 1; continue
        if BAD.search(t): c['drop_markup'] += 1; continue
        docs.append({'text': t.strip()})
        if cap and len(docs) >= cap: break
    if cap and len(docs) >= cap: break
print('NEMOHQ_FILTER', part, json.dumps(dict(c)), 'kept', len(docs), flush=True)
st = m39lib.finalize(f'nemohq40_p{part:02d}' + ('_test' if cap else ''), docs, prose=True)
