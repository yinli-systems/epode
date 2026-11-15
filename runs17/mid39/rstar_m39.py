"""rstar_m39: microsoft/rStar-Coder (CC-BY-4.0) seed problems, execution-verified in OUR sandbox (2026-11-15).
seed_sft rows (problem, model response, extracted code) joined with seed_testcase (inputs / outputs).  A program is kept
only if it reproduces the expected stdout for EVERY one of up to 10 test inputs (whitespace-normalized), run by
sandbox39 rules (numpy + stdlib, no network / spawning, rlimits, 6 s per input).  Placeholder bodies, "Solution:" lines
and markdown fences rejected.  One program per problem (the shortest passing one).
Plain .py module layout (no chat roles, no fences):
    \"\"\"<problem statement>\"\"\"\n\n<program>\n\n# Example\n# Input:\n# <input lines>\n# Output:\n# <output lines>
usage: rstar_m39.py <sft shards e.g. 0,1,2,3>"""
import os, sys, re, json, random, collections, ast, subprocess, tempfile, shutil
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/opt/t18/weak')
from sandbox39 import PRE, PY, LIM
from m39lib import finalize
PLACE = re.compile(r"(?im)your code here|your code goes here|(?-i:\bTODO\b)|write your code|implement this|^\s*#\s*\.\.\.\s*$")
def run_io(prog, inputs, outputs, t=6):
    d = tempfile.mkdtemp(prefix='sb39r_')
    try:
        p = os.path.join(d, 'prog.py'); open(p, 'w').write(LIM(t) + PRE + '\n' + prog)
        env = {'PATH': '/usr/bin:/bin', 'HOME': d, 'PYTHONHASHSEED': '0', 'OMP_NUM_THREADS': '1'}
        for i, o in zip(inputs, outputs):
            try:
                r = subprocess.run([PY, '-I', p], input=i.encode(), cwd=d, env=env, capture_output=True, timeout=t, start_new_session=True)
            except subprocess.TimeoutExpired: return False
            if r.returncode != 0 or r.stdout.decode(errors='replace').split() != str(o).split(): return False
        return True
    finally: shutil.rmtree(d, ignore_errors=True)
def main(shards):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    C = collections.Counter(); T = {}; want = set()
    for s in shards:
        p = hf_hub_download('microsoft/rStar-Coder', f'seed_sft/data-{s:05d}-of-00020.parquet', repo_type='dataset')
        want |= set(pq.read_table(p, columns=['question_id']).column('question_id').to_pylist())
    for s in range(30):
        p = hf_hub_download('microsoft/rStar-Coder', f'seed_testcase/data-{s:05d}-of-00030.parquet', repo_type='dataset')
        for r in pq.read_table(p, columns=['question_id', 'inputs', 'outputs', 'func_name']).to_pylist():
            if r['question_id'] not in want: continue
            try: ins, outs = json.loads(r['inputs']), json.loads(r['outputs'])
            except Exception: continue
            if r['func_name'] or not ins or len(ins) != len(outs): continue       # stdin / stdout problems only
            T[r['question_id']] = (ins[:10], outs[:10])
    C['testcase_problems'] = len(T); by = collections.defaultdict(list)
    for s in shards:
        p = hf_hub_download('microsoft/rStar-Coder', f'seed_sft/data-{s:05d}-of-00020.parquet', repo_type='dataset')
        for r in pq.read_table(p, columns=['question_id', 'question', 'code']).to_pylist():
            C['sft_rows'] += 1; code = (r['code'] or '').strip()
            if r['question_id'] not in T: C['no_tests'] += 1; continue
            if not code or PLACE.search(code) or '```' in code or re.search(r'(?m)^\s*Solution:', code): C['reject_placeholder_or_layout'] += 1; continue
            try: ast.parse(code)
            except SyntaxError: C['syntax'] += 1; continue
            by[r['question_id']].append((r['question'].strip(), code))
    jobs = []
    for qid, xs in by.items():
        xs.sort(key=lambda x: len(x[1])); jobs.append((qid, xs[:3]))          # try up to 3 candidates, shortest first
    def one(j):
        qid, xs = j; ins, outs = T[qid]
        for q, code in xs:
            if run_io(code, ins, outs): return qid, q, code
        return qid, None, None
    with ThreadPoolExecutor(32) as ex: res = list(ex.map(one, jobs))
    docs = []
    for qid, q, code in res:
        if not q: C['no_candidate_passed'] += 1; continue
        C['passed_problems'] += 1; ins, outs = T[qid]
        ex_in = '\n'.join('# ' + l for l in str(ins[0]).rstrip('\n').split('\n')[:30]); ex_out = '\n'.join('# ' + l for l in str(outs[0]).rstrip('\n').split('\n')[:30])
        qd = q.replace('"""', "'''")
        docs.append({'text': f'"""\n{qd}\n"""\n\n{code}\n\n# Example\n# Input:\n{ex_in}\n# Output:\n{ex_out}\n', 'qs': [q]})
    C['problems_tried'] = len(jobs); C['pass_rate_pct'] = round(100 * C['passed_problems'] / max(1, len(jobs)), 2)
    print('RSTAR', json.dumps(dict(C)), flush=True)
    finalize('rstar_m39', docs)
if __name__ == '__main__':
    main([int(x) for x in sys.argv[1].split(',')])
    print('RSTAR_DONE', flush=True)
