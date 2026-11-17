"""Curated existing SFT sets (kept as written) from the Tulu-3 SFT mixture (ODC-BY): No Robots (human-written answers),
Persona instruction-following with verifiable constraints, CoCoNot (when to decline / ask back), WildGuardMix (safety),
SciRIFF, TableGPT. Identity rows (tulu_hard_coded) and anything naming another assistant are dropped.
usage: curated.py OUT.jsonl"""
import glob, json, random, re, sys
import pyarrow.parquet as pq
CAP = {'ai2-adapt-dev/no_robots_converted': 9500, 'ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980': 12000,
       'ai2-adapt-dev/coconot_converted': 4000, 'ai2-adapt-dev/tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k': 4000,
       'ai2-adapt-dev/tulu_v3.9_sciriff_10k': 2000, 'ai2-adapt-dev/tulu_v3.9_table_gpt_5k': 1000}
BAD = re.compile(r'(\btulu\b|allen ?ai|openai|chatgpt|gpt-4|as an ai\b|as a language model|i am an ai)', re.I)
rows = {k: [] for k in CAP}
for f in sorted(glob.glob('/opt/chat17/data/raw/tulu-3-sft-mixture/data/*.parquet')):
    for r in pq.read_table(f, columns=['messages', 'source']).to_pylist():
        if r['source'] not in CAP: continue
        m = [dict(role=x['role'], content=x['content']) for x in r['messages'] if x['role'] in ('user', 'assistant', 'system') and x['content']]
        if not m or m[-1]['role'] != 'assistant' or any(BAD.search(x['content']) for x in m if x['role'] == 'assistant'): continue
        rows[r['source']].append(dict(src='tulu3/' + r['source'].split('/')[-1], lang='en', messages=m))
rng = random.Random(1234); n = {}
with open(sys.argv[1], 'w') as fo:
    for k, cap in CAP.items():
        rng.shuffle(rows[k]); n[k.split('/')[-1]] = min(cap, len(rows[k]))
        for r in rows[k][:cap]: fo.write(json.dumps(r, ensure_ascii=False) + '\n')
print('CURATED', json.dumps(n))
