"""Math SFT data: NuminaMath-CoT (gsm8k/math/orca/synthetic/cn_k12/amc_aime subsets, decontaminated vs GSM8K test, MATH-500,
AIME/HMMT 2025-26 by 13-gram overlap) + GSM8K train rewritten to end with 'The answer is N.'. usage: r3_math.py OUT.jsonl N"""
import glob, json, random, re, sys
import pandas as pd
from datasets import load_dataset
OUT, N = sys.argv[1], int(sys.argv[2]); R = random.Random(3)
def grams(s, n=13):
    w = re.findall(r'\w+', s.lower()); return {' '.join(w[i:i+n]) for i in range(len(w) - n + 1)}
bad = set()
for t in load_dataset('openai/gsm8k', 'main', split='test')['question']: bad |= grams(t)
for name, col in [('HuggingFaceH4/MATH-500', 'problem'), ('MathArena/aime_2025', 'problem'), ('MathArena/aime_2026', 'problem'),
                  ('MathArena/hmmt_feb_2025', 'problem'), ('MathArena/hmmt_feb_2026', 'problem'), ('MathArena/hmmt_nov_2025', 'problem')]:
    try:
        d = load_dataset(name, split='test' if 'MATH' in name else 'train')
        for t in d[col]: bad |= grams(t)
    except Exception as e: print('decon skip', name, str(e)[:80])
print('decon grams', len(bad), flush=True)
fs = sorted(glob.glob('/opt/hf17/hub/datasets--AI-MO--NuminaMath-CoT/snapshots/*/data/train-*.parquet'))
df = pd.concat([pd.read_parquet(f) for f in fs]); print(df['source'].value_counts().to_dict(), flush=True)
keep = {'gsm8k': 0.12, 'math': 0.25, 'orca_math': 0.15, 'synthetic_math': 0.2, 'cn_k12': 0.18, 'amc_aime': 0.05, 'olympiads': 0.05}
rows = []
for src, frac in keep.items():
    d = df[df.source == src]; d = d[d.solution.str.len().between(150, 3500)]
    d = d.sample(min(len(d), int(N * frac * 1.3)), random_state=1)
    for p, s in zip(d.problem, d.solution):
        if grams(p) & bad: continue
        if '\\boxed' not in s: continue
        rows.append(dict(id=f'nm-{src}-{len(rows)}', src=f'nm_{src}', messages=[{'role': 'user', 'content': p.strip()}, {'role': 'assistant', 'content': s.strip()}]))
gs = load_dataset('openai/gsm8k', 'main', split='train')
for q, a in zip(gs['question'], gs['answer']):
    body, ans = a.split('####'); body = re.sub(r'<<[^>]*>>', '', body).strip(); ans = ans.strip()
    rows.append(dict(id=f'gsm-{len(rows)}', src='gsm8k_train', messages=[{'role': 'user', 'content': q}, {'role': 'assistant', 'content': f"{body}\nThe answer is {ans}."}]))
R.shuffle(rows); rows = rows[:N]
with open(OUT, 'w') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
import collections; print('MATH_SFT', len(rows), collections.Counter(r['src'] for r in rows))
