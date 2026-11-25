"""R17 code + text-reasoning SFT data, execution/gold verified. usage: r17_code.py OUT.jsonl [N_CODE]
 Code: KodCode-V1 problems (decontaminated: benchmark_similarity < 0.85, no filter_reason). The teacher writes a natural answer
   (short approach, one python code block with the required function signature, complexity note; 25% in Chinese).
   The code block is executed against KodCode's pytest tests in an isolated temp dir (timeout, memory limit); only passing answers kept.
 Text reasoning: FOLIO / ProofWriter / LogiQA2-NLI / ReClor style items with gold labels; teacher reasons concisely, kept if the answer matches."""
import json, os, re, sys, random, glob, subprocess, tempfile, resource, collections
from multiprocessing import Pool
sys.path.insert(0, '/opt/saga_loop/code')
from stopclean import clean
TEST_PY = os.environ.get('TEST_PY', '/opt/saga_loop/testenv/bin/python')
OUT = sys.argv[1]; NC = int(sys.argv[2]) if len(sys.argv) > 2 else 24000; R = random.Random(17)
import pyarrow.parquet as pq
EVALQ = set()
rows = []
for f in sorted(glob.glob('/opt/saga_loop/dl/code/kodcode/data/*.parquet')):
    t = pq.read_table(f, columns=['subset', 'question_id', 'question', 'test', 'test_info', 'benchmark_similarity', 'filter_reason', 'gpt_difficulty']).to_pandas()
    t = t[(t.benchmark_similarity.astype(float) < 0.85) & (t.filter_reason.fillna('') == '')]
    rows += t.to_dict('records')
by = collections.defaultdict(list)
for r in rows: by[r['subset']].append(r)
per = max(1, NC // max(1, len(by))); P = []
for k, v in by.items(): R.shuffle(v); P += v[:per]
R.shuffle(P); P = P[:NC]; print('code problems', len(P), {k: min(len(v), per) for k, v in by.items()}, flush=True)
def sig(r):
    try: ti = eval(r['test_info']) if isinstance(r['test_info'], str) else list(r['test_info'])
    except Exception: ti = []
    return '; '.join(x.get('function_declaration', '') for x in ti if isinstance(x, dict)) if ti else ''
def run_tests(args):
    code, test = args
    d = tempfile.mkdtemp(prefix='kod_', dir='/opt/saga_loop/tmp')
    open(f'{d}/solution.py', 'w').write(code); open(f'{d}/test_solution.py', 'w').write(test)
    def lim():
        resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (20, 20)); os.setsid()
    try:
        p = subprocess.run([TEST_PY, '-m', 'pytest', '-x', '-q', '-p', 'no:cacheprovider', 'test_solution.py'], cwd=d, capture_output=True, timeout=30, preexec_fn=lim, env={'PATH': '/usr/bin:/bin', 'HOME': d, 'PYTHONDONTWRITEBYTECODE': '1'})
        ok = p.returncode == 0
    except Exception: ok = False
    subprocess.run(['rm', '-rf', d]); return ok
def code_of(t):
    m = re.findall(r'```(?:python|py)?\s*\n(.*?)```', t, re.S)
    return max(m, key=len) if m else None
from vllm import LLM, SamplingParams
llm = LLM(os.environ['TEACHER'], max_num_seqs=int(os.environ.get('MAXSEQS', '768')), max_num_batched_tokens=int(os.environ.get('MAXBT', '32768')), enable_prefix_caching=True, max_model_len=12288, gpu_memory_utilization=float(os.environ.get('UTIL', '0.42')), seed=17, attention_backend='TRITON_ATTN')
ask = lambda Pm, s: [o.outputs for o in llm.chat(Pm, s, use_tqdm=False)]
SYS = """You are a strong, concise programming assistant. Answer like an expert colleague: one or two sentences on the key idea, then ONE complete python code block
(standard library only, exactly the requested function name and signature, no prints or example usage inside the block), then one line on time/space complexity.
No filler, no restating the problem, no sign-off."""
os.makedirs('/opt/saga_loop/tmp', exist_ok=True)
users = []
for r in P:
    s = sig(r); zh = R.random() < 0.25
    u = r['question'].strip() + (f"\n\nUse this signature: {s}" if s else '')
    if zh: u = "请用中文简要解释思路，然后给出Python代码。\n\n" + u
    users.append(u)
outs = ask([[{'role': 'system', 'content': SYS}, {'role': 'user', 'content': u}] for u in users], SamplingParams(n=2, temperature=0.7, top_p=0.95, max_tokens=1800))
keep = [None] * len(P)
with Pool(48) as pool:
    for k in range(2):
        idx = [i for i in range(len(P)) if keep[i] is None and outs[i][k].finish_reason == 'stop' and code_of(outs[i][k].text)]
        res = pool.map(run_tests, [(code_of(outs[i][k].text), P[i]['test']) for i in idx], chunksize=8)
        for i, ok in zip(idx, res):
            if ok: keep[i] = clean(outs[i][k].text.strip())
CODE = [dict(src='r17_code', messages=[{'role': 'user', 'content': u}, {'role': 'assistant', 'content': a}]) for u, a in zip(users, keep) if a]
print('code kept', len(CODE), 'of', len(P), flush=True)
# text reasoning with gold labels (cached HF datasets)
os.environ['HF_DATASETS_OFFLINE'] = '1'
from datasets import load_dataset
TR = []
def add(q, opts, g, src):
    TR.append(dict(q=q + '\n' + '\n'.join(f"{chr(65 + i)}. {o}" for i, o in enumerate(opts)), gold=chr(65 + g), opt=opts[g], src=src))
import pandas as pd, glob as _g
for r in pd.read_json('/opt/saga_loop/dl/sem/tasksource__folio/folio_v2_train.jsonl', lines=True).to_dict('records'):
    lab = {'True': 0, 'False': 1, 'Uncertain': 2}.get(str(r.get('label')))
    if lab is not None: add(f"Premises:\n{r['premises']}\n\nBased only on the premises, is this conclusion true, false, or uncertain?\nConclusion: {r['conclusion']}", ['True', 'False', 'Uncertain'], lab, 'folio')
pw = pd.concat([pd.read_parquet(f) for f in sorted(_g.glob('/opt/saga_loop/dl/sem/tasksource__proofwriter/data/train-*.parquet'))])
pw['QDep'] = pw['QDep'].astype(int); pw = pd.concat([pw[pw.QDep >= 2].sample(4500, random_state=7), pw[pw.QDep < 2].sample(1500, random_state=7)])
for r in pw.to_dict('records'):
    lab = {'True': 0, 'False': 1, 'Unknown': 2}.get(str(r.get('answer')))
    if lab is not None: add(f"Facts and rules:\n{r['theory']}\n\nQuestion: is the following statement true, false, or unknown (cannot be determined from the facts and rules)?\n{r['question']}", ['True', 'False', 'Unknown'], lab, 'proofwriter')
lq = pd.read_json('/opt/saga_loop/dl/sem/tasksource__logiqa-2.0-nli/train.jsonl', lines=True).sample(6000, random_state=7)
for r in lq.to_dict('records'):
    lab = {'entailment': 0, 'not-entailment': 1}.get(str(r.get('label')))
    if lab is not None: add(f"Passage: {r['premise']}\n\nDoes the passage logically entail this statement?\nStatement: {r['hypothesis']}", ['Yes, it is entailed', 'No, it is not entailed'], lab, 'logiqa2')
print('text reasoning items', len(TR), collections.Counter(t['src'] for t in TR), flush=True)
SYS2 = "Reason carefully and concisely: track each premise and rule, do not assume facts that are not given, then state the answer clearly with its option letter."
o = ask([[{'role': 'system', 'content': SYS2}, {'role': 'user', 'content': t['q']}] for t in TR], SamplingParams(n=2, temperature=0.6, top_p=0.95, max_tokens=1200))
TXT = []
for t, x in zip(TR, o):
    for y in x:
        if y.finish_reason != 'stop': continue
        tail = y.text.strip()[-200:]
        m = re.findall(r'\b([A-C])\b', tail)
        if m and m[-1] == t['gold']: TXT.append(dict(src='r17_' + t['src'], messages=[{'role': 'user', 'content': t['q']}, {'role': 'assistant', 'content': clean(y.text.strip())}])); break
out = CODE + TXT; R.shuffle(out)
with open(OUT, 'w') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('R17_DATA', json.dumps(dict(code=len(CODE), text=len(TXT))), len(out), flush=True)
