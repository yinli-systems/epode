#!/usr/bin/env python3
"""Paloma (allenai/paloma, val split) -> valsuite lm slices. One slice per Paloma source, stratified over its subdomains,
up to N docs per source (seed fixed), docs capped at CAP bytes at a line boundary so every model/tokenizer scores identical bytes.
NOTE: Paloma's official metric uses its own 2048-token windows; this is BPB on whole (capped) docs, comparable across our models only."""
import json, gzip, glob, os, random, sys, hashlib, collections
RAW, OUT = sys.argv[1], sys.argv[2]; N = int(os.environ.get('N', 600)); CAP = 5000; SEED = 20261202
def trim(t):
    b = t.encode()
    if len(b) <= CAP: return t
    c = b[:CAP].decode('utf-8', 'ignore'); k = c.rfind('\n')
    return c[:k] if k >= 1500 else c
os.makedirs(f'{OUT}/lm', exist_ok=True); man = {'name': 'paloma_val_v1', 'n_per_source': N, 'cap_bytes': CAP, 'seed': SEED, 'slices': {}}
for src in sorted(os.listdir(RAW)):
    files = sorted(glob.glob(f'{RAW}/{src}/val/**/*.gz', recursive=True)) or sorted(glob.glob(f'{RAW}/{src}/val/**/*.jsonl', recursive=True))
    if not files: continue
    by = collections.defaultdict(list)
    for f in files:
        sub = os.path.relpath(f, f'{RAW}/{src}/val').split('/')[0].replace('.jsonl.gz', '').replace('.jsonl', '')
        op = gzip.open if f.endswith('.gz') else open
        for l in op(f, 'rt'):
            t = json.loads(l).get('text', '')
            if len(t.strip()) >= 50: by[sub].append(t)
    subs = sorted(by); rnd = random.Random(f'{SEED}-{src}'); per = max(1, N // len(subs)); pick = []
    for s in subs:
        pool = sorted(by[s]); pick += rnd.sample(pool, min(per, len(pool)))
    name = src.replace('-', '_').replace('.', '_')
    lang = 'python' if 'program' in src else 'en'
    p = f'{OUT}/lm/{name}.b4k.jsonl'
    with open(p, 'w') as f:
        for t in pick: f.write(json.dumps({'text': trim(t), 'lang': lang, 'domain': 'paloma_' + name}, ensure_ascii=False) + '\n')
    man['slices'][name] = {'src': src, 'subdomains': len(subs), 'n': len(pick), 'md5': hashlib.md5(open(p, 'rb').read()).hexdigest()}
    print(name, len(subs), len(pick), flush=True)
json.dump(man, open(f'{OUT}/manifest.json', 'w'), indent=1)
