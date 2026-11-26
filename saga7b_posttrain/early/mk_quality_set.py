# Fixed quality set for the FP8 vs NVFP4 teacher comparison (evaluation only, never used as training data):
#   mmlu_pro: 600 random MMLU-Pro test questions (10 options, gold letter)
#   math: 500 random math_hard problems (gold boxed answer)
#   rewrite: the first 300 Wikipedia passages of bench_prompts.jsonl (fact retention is measured against the source text)
import json, random
from datasets import load_dataset
R = random.Random(42); out = []
ds = load_dataset('TIGER-Lab/MMLU-Pro', split='test', cache_dir='/opt/hf17/datasets')
idx = list(range(len(ds))); R.shuffle(idx); L = 'ABCDEFGHIJ'
for i in idx[:600]:
    r = ds[i]; opts = '\n'.join(f'{L[j]}. {o}' for j, o in enumerate(r['options']))
    out.append(dict(kind='mmlu_pro', q=f"{r['question']}\n\n{opts}\n\nStart your reply with \"Answer: X\" (the letter of the correct option), then give a one-sentence reason.", gold=r['answer']))


def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d: d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1]


rows = [json.loads(l) for l in open('/opt/saga_loop/data/big/math_hard.jsonl')]; R.shuffle(rows); n = 0
for r in rows:
    g = boxed(r['messages'][1]['content'])
    if not g: continue
    out.append(dict(kind='math', q='Solve the problem step by step and end with "The final answer is $\\boxed{...}$."\n\nProblem: ' + r['messages'][0]['content'], gold=g)); n += 1
    if n >= 500: break
for k, l in enumerate(open('/opt/saga_loop/distill/bench_prompts.jsonl')):
    if k >= 300: break
    r = json.loads(l)
    out.append(dict(kind='rewrite', q='Rewrite the following Wikipedia passage as a clear, information-dense textbook section for students. Keep every fact. '
                    'Do not add facts that are not in the passage.\n\nTitle: ' + r['title'] + '\n\n' + r['doc'], gold=r['doc']))
with open('/opt/saga_loop/distill/quality_set.jsonl', 'w') as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + '\n')
print('QSET', {k: sum(o['kind'] == k for o in out) for k in ('mmlu_pro', 'math', 'rewrite')})
