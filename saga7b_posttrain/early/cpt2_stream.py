"""Memory-bounded L2 corpus builder (replaces cpt2_data.py, which OOM'd the pod). Each worker handles ONE parquet part and
streams its outputs to per-part files; only counts come back. Pool size 4 (~20-30 GB peak each). Same recipe:
long docs >= 30k chars (cap 600k) + same-domain groups of 8k-30k-char docs into 250k-520k-char sequences + 3% short docs.
Then budget-limited concatenation (streamed) and books (streamed per parquet, cap 1.2M chars).
usage: cpt2_stream.py OUT LONG_TOK_M SHORT_TOK_M"""
import glob, json, os, random, sys, collections, gc
from urllib.parse import urlparse
import pyarrow.parquet as pq
from multiprocessing import Pool
OUT = sys.argv[1]; LT, ST = [float(x) * 1e6 * 4.2 for x in sys.argv[2:4]]; P = f'{OUT}/parts'; os.makedirs(P, exist_ok=True)
def scan(p):
    i = os.path.basename(p).split('.')[0]; R = random.Random(hash(p) & 0xffff)
    if os.path.exists(f'{P}/{i}.done'): return json.load(open(f'{P}/{i}.done'))
    mid = collections.defaultdict(list); nl = ns = ng = 0
    pf = pq.ParquetFile(p)
    with open(f'{P}/{i}_long.jsonl', 'w') as fl, open(f'{P}/{i}_short.jsonl', 'w') as fs:
        for b in pf.iter_batches(batch_size=20000, columns=['text', 'metadata']):
            for t, m in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
                n = len(t)
                if n >= 30000: fl.write(json.dumps({'text': t[:600000]}, ensure_ascii=False) + '\n'); nl += min(n, 600000)
                elif n >= 8000:
                    try: url = (json.loads(m) if isinstance(m, str) else (m or {})).get('url', '')
                    except Exception: url = ''
                    d = urlparse(url).netloc
                    if d: mid[d].append(t)
                elif 1500 <= n < 12000 and R.random() < 0.03: fs.write(json.dumps({'text': t}, ensure_ascii=False) + '\n'); ns += n
        for dom, docs in mid.items():
            if len(docs) < 4: continue
            R.shuffle(docs); cur, n, tgt = [], 0, R.randint(250000, 520000)
            for d in docs:
                cur.append(d); n += len(d)
                if n >= tgt: s = '\n\n'.join(cur); fl.write(json.dumps({'text': s}, ensure_ascii=False) + '\n'); nl += len(s); ng += 1; cur, n, tgt = [], 0, R.randint(250000, 520000)
    del mid; gc.collect()
    r = dict(part=i, long_chars=nl, grouped=ng, short_chars=ns); json.dump(r, open(f'{P}/{i}.done', 'w')); return r
parts = sorted(glob.glob('/opt/data40/nemo_hq/raw/High-Quality/part_*.parquet'))
with Pool(4) as pool:
    for r in pool.imap_unordered(scan, parts): print('PART', json.dumps(r), flush=True)
def concat(kind, budget, out):
    n = 0
    with open(out, 'w') as fo:
        for f in sorted(glob.glob(f'{P}/*_{kind}.jsonl')):
            for l in open(f):
                if n >= budget: return n
                fo.write(l); n += len(l)
    return n
nl = concat('long', LT, f'{OUT}/long_web.jsonl'); ns = concat('short', ST, f'{OUT}/short_web.jsonl')
seen, nb = set(), 0
with open(f'{OUT}/books.jsonl', 'w') as f:
    for p in sorted(glob.glob('/opt/data27/raw/deepmind__narrativeqa/data/*.parquet')):
        for b in pq.ParquetFile(p).iter_batches(batch_size=200, columns=['document']):
            for d in b.column(0).to_pylist():
                if d['id'] in seen or not d.get('text') or len(d['text']) < 60000: continue
                seen.add(d['id']); f.write(json.dumps({'text': d['text'][:1200000]}, ensure_ascii=False) + '\n'); nb += min(len(d['text']), 1200000)
print('CPT2_DATA long_chars', nl, 'short_chars', ns, 'books', len(seen), 'books_chars', nb, flush=True)
