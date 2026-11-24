"""Batch judge: loads the teacher ONCE and scores many transcript sets with both rubrics (judge2 + strict judge3) in a single
vLLM call. Writes /opt/chat17/chat_eval/judge2_<N>.json and judge3_<N>.json (same format as judge.py / judge3.py).
usage: judge_batch.py UTIL NAME [NAME ...]"""
import json, re, sys, os
from vllm import LLM, SamplingParams
U = float(sys.argv[1]); NAMES = sys.argv[2:]; O = '/opt/chat17/chat_eval'
grab = lambda f: open(f).read().split('P = """')[1].split('"""')[0]
P2, P3 = grab('/opt/saga_loop/code/judge.py'), grab('/opt/saga_loop/code/judge3.py')
def show(c): return '\n\n'.join(('USER: ' if m['role'] == 'user' else 'ASSISTANT: ') + m['content'] for m in c)
jobs = []
for n in NAMES:
    rows = [json.loads(l) for l in open(f'{O}/{n}.jsonl')]
    for tag, P in (('judge2', P2), ('judge3', P3)):
        if os.path.exists(f'{O}/{tag}_{n}.json'): continue
        for r in rows: jobs.append((n, tag, r['suite'], [{'role': 'user', 'content': P.format(conv=show(r['conv'])[-40000:])}]))
print('JOBS', len(jobs), flush=True)
if jobs:
    llm = LLM(os.environ['TEACHER'], gpu_memory_utilization=U, max_model_len=16384, seed=1, attention_backend='TRITON_ATTN', max_num_seqs=512)
    outs = llm.chat([j[3] for j in jobs], SamplingParams(temperature=0.0, max_tokens=400), use_tqdm=False)
    agg = {}
    for (n, tag, suite, _), o in zip(jobs, outs):
        a = agg.setdefault((n, tag), dict(by={}, fail=0)); m = re.findall(r'Rating:\s*\**\s*\[?\[?\s*(\d+(?:\.\d+)?)', o.outputs[0].text)
        if m: a['by'].setdefault(suite, []).append(min(10.0, float(m[-1])))
        else: a['fail'] += 1
    for (n, tag), a in agg.items():
        allv = [x for v in a['by'].values() for x in v]
        res = dict(name=n, all=round(sum(allv) / max(1, len(allv)), 3), n=len(allv), fail=a['fail'], suites={s: dict(mean=round(sum(v) / len(v), 3), n=len(v)) for s, v in a['by'].items()})
        json.dump(res, open(f'{O}/{tag}_{n}.json', 'w'), indent=1); print(tag.upper(), json.dumps(res), flush=True)
