"""Saga v2 knowledge CPT corpus (streamed, memory-bounded): writes OUT/<source>.jsonl {"text"} with per-source char budgets.
Sources: Wikipedia en/zh (articles >= 1500 chars), opencsg chinese-fineweb-edu-v2, fineweb-edu (local smollm), Nemotron-CC-HQ medium
docs (from prep 'knowledge' parts), fineweb-2 x14 languages, PG-19 books (cap 600k chars). usage: kcpt2.py OUT"""
import glob, json, os, sys, gzip
import pyarrow.parquet as pq
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); D = '/opt/saga_loop/dl'; G = 1e9
def rows(path, col='text'):
    if path.endswith('.parquet'):
        pf = pq.ParquetFile(path); cols = [c for c in pf.schema_arrow.names if c in (col, 'content', 'text')][:1] or [pf.schema_arrow.names[0]]
        for b in pf.iter_batches(batch_size=5000, columns=cols):
            for t in b.column(0).to_pylist(): yield t or ''
    else:
        op = gzip.open if path.endswith('.gz') else open
        for l in op(path, 'rt'):
            try: r = json.loads(l); yield r.get('text') or r.get('content') or ''
            except Exception: pass
def write(name, files, budget_chars, minlen=600, cap=None):
    n = docs = 0
    with open(f'{OUT}/{name}.jsonl', 'w') as f:
        for p in files:
            for t in rows(p):
                if len(t) < minlen: continue
                if cap: t = t[:cap]
                f.write(json.dumps({'text': t}, ensure_ascii=False) + '\n'); n += len(t); docs += 1
                if n >= budget_chars: print('SRC', name, docs, 'docs', round(n / G, 2), 'Gchars', flush=True); return n
    print('SRC', name, docs, 'docs', round(n / G, 2), 'Gchars', flush=True); return n
tot = 0
tot += write('wiki_en', sorted(glob.glob(f'{D}/wiki_en/**/*.parquet', recursive=True)), 9 * G, 1500)
tot += write('wiki_zh', sorted(glob.glob(f'{D}/wiki_zh/**/*.parquet', recursive=True)), 1.2 * G, 300)
tot += write('zh_edu', sorted(glob.glob(f'{D}/zh_fineweb_edu/**/*.*', recursive=True)), 3.5 * G, 300)
tot += write('fineweb_edu', sorted(glob.glob('/opt/data27/raw/HuggingFaceTB__smollm-corpus/**/*.parquet', recursive=True)), 2.5 * G)
tot += write('nemo_hq_med', sorted(glob.glob('/opt/saga_loop/data/big/know_parts/*nemo*.jsonl')), 3 * G)
for d in sorted(glob.glob(f'{D}/fw2_*')):
    tot += write(os.path.basename(d), sorted(glob.glob(f'{d}/**/*.parquet', recursive=True)), 0.35 * G, 400)
tot += write('pg19', sorted(glob.glob(f'{D}/pg19/**/*.*', recursive=True)), 1.5 * G, 20000, cap=600000)
print('KCPT2_DONE total_Gchars', round(tot / G, 2), 'approx_Btokens', round(tot / 4.0e9, 2), flush=True)
