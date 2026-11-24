"""Long-context continued-pretraining corpus (ProLong / Fu et al. 2024 recipe): natural long documents with LM loss on
all tokens + high-quality short documents. Outputs OUT/{long_web,books,short_web}.jsonl with {"text"}.
  long_web : Nemotron-CC High-Quality docs of 30k-400k chars (~7k-100k tokens)   (per-length upsampling)
  books    : NarrativeQA Gutenberg books / scripts (unique documents)
  short_web: Nemotron-CC High-Quality docs < 12k chars (random)
usage: cpt_data.py OUT LONG_TOK_M BOOK_TOK_M SHORT_TOK_M   (token budgets in millions, ~4.2 chars/token)"""
import glob, json, os, random, sys
import pyarrow.parquet as pq
OUT = sys.argv[1]; LT, BT, ST = [float(x) * 1e6 * 4.2 for x in sys.argv[2:5]]; os.makedirs(OUT, exist_ok=True)
R = random.Random(32)
parts = sorted(glob.glob('/opt/data40/nemo_hq/raw/High-Quality/part_*.parquet')); R.shuffle(parts)
lw, sw, nl, ns = open(f'{OUT}/long_web.jsonl', 'w'), open(f'{OUT}/short_web.jsonl', 'w'), 0, 0
for p in parts:
    if nl >= LT and ns >= ST: break
    for t in pq.read_table(p, columns=['text']).column('text').to_pylist():
        n = len(t)
        if 30000 <= n <= 400000 and nl < LT: lw.write(json.dumps({'text': t}, ensure_ascii=False) + '\n'); nl += n
        elif 1500 <= n < 12000 and ns < ST and R.random() < 0.05: sw.write(json.dumps({'text': t}, ensure_ascii=False) + '\n'); ns += n
    print('PART', p[-20:], 'long_chars', nl, 'short_chars', ns, flush=True)
lw.close(); sw.close()
seen, nb = set(), 0
with open(f'{OUT}/books.jsonl', 'w') as f:
    fs = sorted(glob.glob('/opt/data27/raw/deepmind__narrativeqa/data/train-*.parquet')); R.shuffle(fs)
    for p in fs:
        if nb >= BT: break
        for d in pq.read_table(p, columns=['document']).column('document').to_pylist():
            if d['id'] in seen or not d.get('text'): continue
            seen.add(d['id']); t = d['text']
            if len(t) < 40000: continue
            f.write(json.dumps({'text': t[:600000]}, ensure_ascii=False) + '\n'); nb += min(len(t), 600000)
            if nb >= BT: break
print('CPT_DATA long_chars', nl, 'books_chars', nb, 'books', len(seen), 'short_chars', ns)
