"""Math + code pretraining text for the K stage -> /opt/saga_loop/data/kmix/{numina_text,kodcode_text,finemath}.jsonl ({"text":...})"""
import json, glob, os, random, re
import pyarrow.parquet as pq
R = random.Random(5); O = '/opt/saga_loop/data/kmix'
EVQ = set()
try: EVQ = set(json.loads(l)['q'][:200] for l in open('/opt/saga_loop/eval/semset.jsonl'))
except Exception: pass
n = 0
with open(f'{O}/numina_text.jsonl', 'w') as g:
    for l in open('/opt/saga_loop/data/big/math_big.jsonl'):
        r = json.loads(l); q = r['messages'][0]['content']; a = r['messages'][-1]['content']
        if q[:200] in EVQ: continue
        zh = bool(re.search(r'[一-鿿]', q))
        g.write(json.dumps(dict(text=(f"问题：{q}\n\n解答：{a}" if zh else f"Problem: {q}\n\nSolution: {a}")), ensure_ascii=False) + '\n'); n += 1
print('numina_text', n, flush=True)
n = 0
with open(f'{O}/kodcode_text.jsonl', 'w') as g:
    for f in sorted(glob.glob('/opt/saga_loop/dl/code/kodcode/data/*.parquet')):
        t = pq.read_table(f, columns=['question', 'solution', 'test', 'benchmark_similarity']).to_pandas()
        t = t[t.benchmark_similarity.astype(float) < 0.85]
        for r in t.itertuples():
            g.write(json.dumps(dict(text=f"{r.question.strip()}\n\n```python\n{r.solution.strip()}\n```\n\nTests:\n```python\n{r.test.strip()[:4000]}\n```"), ensure_ascii=False) + '\n'); n += 1
print('kodcode_text', n, flush=True)
n = 0; fm = sorted(glob.glob('/opt/saga_loop/dl/code/finemath/**/*.parquet', recursive=True))
with open(f'{O}/finemath.jsonl', 'w') as g:
    for f in fm:
        t = pq.read_table(f, columns=['text']).to_pandas()
        for x in t.text:
            if len(x) > 500: g.write(json.dumps(dict(text=x), ensure_ascii=False) + '\n'); n += 1
print('finemath', n, 'files', len(fm), flush=True)
s = json.load(open('/opt/saga_loop/code/src_k.json'))
s += [['numina_text', f'{O}/numina_text.jsonl', 'lm', 99999999, 1.0, False], ['kodcode_text', f'{O}/kodcode_text.jsonl', 'lm', 99999999, 1.0, False], ['finemath', f'{O}/finemath.jsonl', 'lm', 99999999, 1.0, False]]
json.dump(s, open('/opt/saga_loop/code/src_k2.json', 'w'), indent=0); print('KMATH_DONE', flush=True)
