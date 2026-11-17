"""Trainer smoke-test data (not a training mix): 30,000 Tulu-3 SFT conversations (ODC-BY) as chat jsonl, decontaminated.
usage: smoke_data.py OUT.jsonl"""
import glob, json, random, sys
import pyarrow.parquet as pq
out = sys.argv[1]; rows = []
for f in sorted(glob.glob('/opt/chat17/data/raw/tulu-3-sft-mixture/data/*.parquet')):
    for r in pq.read_table(f, columns=['messages', 'source']).to_pylist():
        m = [x for x in r['messages'] if x['role'] in ('user', 'assistant', 'system') and x['content']]
        if m and m[-1]['role'] == 'assistant': rows.append(dict(src=r['source'], messages=[dict(role=x['role'], content=x['content']) for x in m]))
random.Random(1).shuffle(rows)
with open(out, 'w') as fo:
    for r in rows[:30000]: fo.write(json.dumps(r, ensure_ascii=False) + '\n')
print('SMOKE_DATA', min(30000, len(rows)), 'of', len(rows))
