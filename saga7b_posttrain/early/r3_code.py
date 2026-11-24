"""Verified code SFT: teacher (Qwen3-30B-A3B-Instruct-2507) solves code_contests train problems (cf_rating <= 2000 or unrated
easy sources) in Python with a short explanation; every solution is executed on public + private + generated tests
(<= 12 cases, 4 s each) and kept only if all pass. usage: r3_code.py gen|verify WORKDIR N"""
import json, os, re, sys, random, subprocess, tempfile
from multiprocessing import Pool
st, W, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(W, exist_ok=True)
SYS = """You are Saga, an expert competitive programmer and a clear teacher. Solve the problem in Python 3.
First explain the key idea in a few sentences (and the complexity), then give one complete program in a ```python block that
reads stdin and writes stdout. Be correct and efficient; no placeholder code."""
def tests(r):
    ts = []
    for k in ['public_tests', 'private_tests', 'generated_tests']:
        t = r[k]; ts += [(str(a), str(b)) for a, b in zip(t['input'], t['output'])]
    return ts[:12]
if st == 'gen':
    import glob, pandas as pd
    from vllm import LLM, SamplingParams
    fs = sorted(glob.glob('/opt/hf17/hub/datasets--deepmind--code_contests/snapshots/*/data/train-*.parquet'))
    cols = ['name', 'description', 'cf_rating', 'public_tests', 'private_tests', 'generated_tests']
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in fs]).to_dict('records'); print('CC rows', len(d), flush=True)
    R = random.Random(5); idx = list(range(len(d))); R.shuffle(idx); rows = []
    for i in idx:
        r = d[i]
        if r['cf_rating'] and r['cf_rating'] > 2000: continue
        if len(r['description']) > 6000 or len(tests(r)) < 2: continue
        rows.append(dict(id=r['name'], desc=r['description'], tests=tests(r)))
        if len(rows) >= N: break
    llm = LLM(os.environ['TEACHER'], max_model_len=16384, gpu_memory_utilization=float(os.environ.get('UTIL','0.30')), seed=9, attention_backend='TRITON_ATTN')
    outs = llm.chat([[{'role': 'system', 'content': SYS}, {'role': 'user', 'content': r['desc']}] for r in rows],
                    SamplingParams(n=int(os.environ.get('CODE_N','1')), temperature=0.6, top_p=0.95, max_tokens=2048, seed=9))
    with open(f'{W}/code_gen.jsonl', 'w') as f:
        for r, o in zip(rows, outs): f.write(json.dumps(dict(r, cands=[x.text for x in o.outputs])) + '\n')
    print('CODE_GEN', len(rows))
else:
    def run(job):
        code, ts = job
        with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f: f.write(code); p = f.name
        try:
            for i, o in ts:
                try:
                    q = subprocess.run([sys.executable, p], input=i, capture_output=True, text=True, timeout=4)
                except subprocess.TimeoutExpired: return False
                if q.returncode or q.stdout.split() != o.split(): return False
            return True
        finally: os.unlink(p)
    rows = [json.loads(l) for l in open(f'{W}/code_gen.jsonl')]; jobs, keys = [], []
    for r in rows:
        for j, c in enumerate(r['cands']):
            m = re.findall(r'```python\n(.*?)```', c, re.S)
            if m: jobs.append((m[-1], r['tests'])); keys.append((r['id'], j))
    with Pool(96) as pool: ok = pool.map(run, jobs, chunksize=4)
    good = {}; [good.setdefault(k[0], k[1]) for k, v in zip(keys, ok) if v]
    with open(f'{W}/code_sft.jsonl', 'w') as f:
        for r in rows:
            if r['id'] in good:
                f.write(json.dumps(dict(id='cc-' + r['id'], src='code_contests_verified', messages=[{'role': 'user', 'content': r['desc']},
                        {'role': 'assistant', 'content': r['cands'][good[r['id']]].strip()}]), ensure_ascii=False) + '\n')
    print('CODE_VERIFY', len(rows), 'cands', len(jobs), 'pass', sum(ok), 'problems_kept', len(good))
