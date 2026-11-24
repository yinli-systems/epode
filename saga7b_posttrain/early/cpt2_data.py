"""L2 (64k-128k) long-context CPT corpus. Natural long text with LM loss on every token:
  long_web : all Nemotron-CC-HQ docs >= 30k chars (cap 600k)  +  same-domain concatenations of 8k-30k-char docs into
             250k-520k-char sequences (~60k-124k tokens; ProLong-style grouping of related docs)
  books    : every unique NarrativeQA book/script, cap 1.2M chars
  short_web: HQ docs 1.5k-12k chars (~25% of tokens)
usage: cpt2_data.py OUT LONG_TOK_M SHORT_TOK_M"""
import glob, json, os, random, sys, collections
from urllib.parse import urlparse
import pyarrow.parquet as pq
from multiprocessing import Pool
OUT = sys.argv[1]; LT, ST = [float(x) * 1e6 * 4.2 for x in sys.argv[2:4]]; os.makedirs(OUT, exist_ok=True)
def scan(p):
    tb = pq.read_table(p, columns=['text', 'metadata']); R = random.Random(hash(p) & 0xffff)
    longd, mid, short = [], collections.defaultdict(list), []
    for t, m in zip(tb.column('text').to_pylist(), tb.column('metadata').to_pylist()):
        n = len(t)
        if n >= 30000: longd.append(t[:600000])
        elif n >= 8000:
            try: url = (json.loads(m) if isinstance(m, str) else (m or {})).get('url', '')
            except Exception: url = ''
            mid[urlparse(url).netloc or 'nodomain'].append(t)
        elif 1500 <= n < 12000 and R.random() < 0.03: short.append(t)
    grouped = []
    for dom, docs in mid.items():
        if dom == 'nodomain' or len(docs) < 4: continue
        R.shuffle(docs); cur, n = [], 0; tgt = R.randint(250000, 520000)
        for d in docs:
            cur.append(d); n += len(d)
            if n >= tgt: grouped.append('\n\n'.join(cur)); cur, n = [], 0; tgt = R.randint(250000, 520000)
    return longd, grouped, short
parts = sorted(glob.glob('/opt/data40/nemo_hq/raw/High-Quality/part_*.parquet'))
with Pool(20) as pool: res = pool.map(scan, parts)
R = random.Random(64); L, G, S = [x for r in res for x in r[0]], [x for r in res for x in r[1]], [x for r in res for x in r[2]]
R.shuffle(L); R.shuffle(G); R.shuffle(S)
print('scan long', len(L), sum(map(len, L)), 'grouped', len(G), sum(map(len, G)), 'short', len(S), flush=True)
n = 0
with open(f'{OUT}/long_web.jsonl', 'w') as f:
    for t in [x for pair in zip(G, L) for x in pair] + L[len(G):] + G[len(L):]:
        if n >= LT: break
        f.write(json.dumps({'text': t}, ensure_ascii=False) + '\n'); n += len(t)
nl = n; n = 0
with open(f'{OUT}/short_web.jsonl', 'w') as f:
    for t in S:
        if n >= ST: break
        f.write(json.dumps({'text': t}, ensure_ascii=False) + '\n'); n += len(t)
ns = n; seen, nb = set(), 0
with open(f'{OUT}/books.jsonl', 'w') as f:
    for p in sorted(glob.glob('/opt/data27/raw/deepmind__narrativeqa/data/*.parquet')):
        for d in pq.read_table(p, columns=['document']).column('document').to_pylist():
            if d['id'] in seen or not d.get('text') or len(d['text']) < 60000: continue
            seen.add(d['id']); f.write(json.dumps({'text': d['text'][:1200000]}, ensure_ascii=False) + '\n'); nb += min(len(d['text']), 1200000)
print('CPT2_DATA long_chars', nl, 'short_chars', ns, 'books', len(seen), 'books_chars', nb)
