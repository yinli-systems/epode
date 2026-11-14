#!/usr/bin/env python3
"""code27_kod (2026-11-14): execution-verified Python, re-run here. Source: KodCode-V1 train (CC BY-NC 4.0; the model is
non-commercial). Each item is a problem, a solution and its pytest unit tests; we run the tests against the solution again,
in its own subprocess (empty temporary directory, minimal environment, CPU / memory / file-size / open-file limits,
its own process group killed on timeout), and keep the item only when pytest reports every test passed.
Weak tests: the item is also run with every top-level function replaced by one returning None and every class by an
empty one; when the tests still pass, they check nothing and the item is dropped.
Selection: subsets Filter and Evol dropped (30-item audit); chat phrasing dropped; KodCode's benchmark similarity < 0.70; one style per seed question (instruct / complete / online_judge are
rewrites of the same seed), chosen by hash; tests that need pytest fixtures or parameters are allowed (pytest runs them).
Layouts: problem -> ```python solution``` -> unit tests (60%), or one Python file with the problem as a docstring, the
solution and its tests (40%); "complete"-style problems (a function stub) keep the stub as the problem. The line that
imports the solution module is removed from the shown tests. Every document passes data19's 13-token decontamination
(HumanEval(+), MBPP(+), LiveCodeBench, CRUXEval, ... in the Decon65 / decon18 indexes). Halves go to worker 0 or 1 by
the parity of the text hash.
usage: KF19_ROOT=/opt/data27 build27_code.py control <n>       (positive and negative control on n items, no output)
       KF19_ROOT=/opt/data27 build27_code.py build [limit] [workers]"""
import glob, hashlib, json, os, random, re, resource, shutil, signal, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('RAYON_NUM_THREADS', '1')
sys.path.insert(0, '/opt/keyframe-v12-20261106')
import pyarrow.parquet as pq
R = '/opt/data27/raw/KodCode__KodCode-V1/data'; TMP = '/opt/data27/tmp/exec27'; PY = '/opt/omni-tide-20261102/.venv/bin/python'
SIM = 0.70; TIMEOUT = 30
DROP_SUBSETS = {'Filter', 'Evol'}            # audit: 2 of 9 Filter items and 1 of 1 Evol item bad (vague specs, environment-dependent tests)
CHAT_RE = re.compile(r"(?i)(i need help|help me|my attempt|here is my|here's my|thanks in advance|let's break this down|as an ai\b)")
TEST_START = re.compile(r'^(#.*\b[Tt]ests?\b.*|def test_\w+|from solution import.*|import pytest\s*|class Test\w*.*|if __name__ == .__main__.:.*)$', re.M)
HEAD_RE = re.compile(r'^[ \t]*-{3,}[ \t]*([^-\n]+?)[ \t]*-{3,}[ \t]*$', re.M)
IMPORT_RE = re.compile(r'^\s*(from\s+solution\s+import\s+[^\n]*|import\s+solution\s*)$', re.M)

def items():
    rows = []
    for f in sorted(glob.glob(f'{R}/train-*.parquet')):
        for r in pq.read_table(f, columns=['style', 'subset', 'question_id', 'question', 'solution', 'test', 'benchmark_similarity']).to_pylist():
            if (r['benchmark_similarity'] or 0) >= SIM: continue
            if not (r['question'] and r['solution'] and r['test']): continue
            if r['subset'] in DROP_SUBSETS or CHAT_RE.search(r['question']) or CHAT_RE.search(r['solution'][:400]): continue
            rows.append(r)
    seeds = {}
    for r in rows:                                    # one style per seed question: Taco_123_I / Taco_123_C / Taco_123_OJ
        seed = re.sub(r'_(I|C|OJ)$', '', r['question_id'])
        h = hashlib.md5((seed + r['style']).encode()).hexdigest()
        if seed not in seeds or h < seeds[seed][0]: seeds[seed] = (h, r)
    out = [v[1] for v in seeds.values()]; random.Random(27).shuffle(out)
    return len(rows), out

def limits():
    os.nice(19)
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20)); resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20)); resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))

def run(solution, test):
    d = tempfile.mkdtemp(dir=TMP); p = None
    try:
        open(f'{d}/solution.py', 'w').write(solution)
        if not IMPORT_RE.search(test): test = 'from solution import *\n' + test
        open(f'{d}/test_solution.py', 'w').write(test)
        env = dict(PATH='/usr/bin:/bin', HOME=d, PYTHONDONTWRITEBYTECODE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MPLBACKEND='Agg')
        p = subprocess.Popen([PY, '-m', 'pytest', '-x', '-q', '-p', 'no:cacheprovider', '--no-header', '-o', 'addopts=', 'test_solution.py'],
                             cwd=d, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             preexec_fn=limits, start_new_session=True)
        try:
            out = p.communicate(timeout=TIMEOUT)[0].decode('utf-8', 'replace')
        except subprocess.TimeoutExpired:
            try: os.killpg(p.pid, signal.SIGKILL)
            except Exception: pass
            p.communicate(); return 'timeout'
        tail = out.strip().split('\n')[-1] if out.strip() else ''
        if p.returncode == 0 and re.search(r'\b\d+ passed\b', tail) and not re.search(r'failed|error', tail): return 'pass'
        return 'no_tests' if p.returncode == 5 else 'fail'
    finally:
        if p is not None:
            try: os.killpg(p.pid, signal.SIGKILL)
            except Exception: pass
        shutil.rmtree(d, ignore_errors=True)

def render(r):
    q, s = HEAD_RE.sub(lambda m: m.group(1), r['question']).strip(), r['solution'].strip()
    if r['style'] == 'complete':                        # 21% of the stubs carry the unit tests: shown once, after the solution
        m = TEST_START.search(q)
        if m: q = q[:m.start()].rstrip()
    t = IMPORT_RE.sub('', r['test']).strip() if 'solution.' not in r['test'] else r['test'].strip()
    t = re.sub(r'\n{3,}', '\n\n', t)
    h = int(hashlib.md5(r['question_id'].encode()).hexdigest(), 16)
    if r['style'] == 'complete':
        return f"Complete the following Python code.\n```python\n{q}\n```\n\nSolution:\n```python\n{s}\n```\n\nUnit tests:\n```python\n{t}\n```"
    if h % 5 < 3:
        return f"{q}\n\n```python\n{s}\n```\n\nUnit tests:\n```python\n{t}\n```"
    qd = q.replace('"""', "'''")
    return f'"""\n{qd}\n"""\n\n{s}\n\n\n# Tests\n{t}\n'

def stub(r):                                           # control: every top-level function returns None, every class does nothing
    s = r['solution']; fn = re.findall(r'^def (\w+)\(', s, re.M); cl = re.findall(r'^class (\w+)\b', s, re.M)
    add = [f'def {n}(*a, **k):\n    return None' for n in fn]
    add += [f'class {c}:\n    def __init__(self, *a, **k): pass\n    def __getattr__(self, n): return lambda *a, **k: None' for c in cl]
    return s + '\n\n' + '\n\n'.join(add) + '\n'

def verify(r):                                         # kept only if the tests pass with the solution AND fail with the stub
    g = run(r['solution'], r['test'])
    if g != 'pass': return g
    return 'pass' if run(stub(r), r['test']) == 'fail' else 'weak_tests'

if __name__ == '__main__':
    os.makedirs(TMP, exist_ok=True); mode = sys.argv[1]
    n_rows, its = items(); print('selected', n_rows, 'rows with similarity <', SIM, '->', len(its), 'seed questions', flush=True)
    if mode == 'control':
        n = int(sys.argv[2]); sub = its[:n]; t0 = time.time()
        with ThreadPoolExecutor(16) as ex:
            pos = list(ex.map(lambda r: run(r['solution'], r['test']), sub))
            neg = list(ex.map(lambda r: run(stub(r), r['test']), sub))
        from collections import Counter
        print('CONTROL gold', dict(Counter(pos)), 'stubbed', dict(Counter(neg)), 'stub passes:',
              [r['question_id'] for r, x in zip(sub, neg) if x == 'pass'][:10], f'{time.time() - t0:.0f}s', flush=True)
        os.makedirs('/opt/data27/pilot', exist_ok=True)
        with open('/opt/data27/pilot/code27_kod.jsonl', 'w') as f:
            for r, x in list(zip(sub, pos))[:60]:
                if x == 'pass': f.write(json.dumps(dict(id=r['question_id'], subset=r['subset'], style=r['style'], text=render(r)), ensure_ascii=False) + '\n')
        sys.exit(0)
    import data19 as D
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else len(its); workers = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    its = its[:limit]; decon = D.Decon(); W = {}
    for k in (0, 1):
        w = D.Writer('code27_kod', decon); w.dir = f'{D.OUT}/w{k}/code27_kod'; os.makedirs(w.dir, exist_ok=True); W[k] = w
    c = {'pass': 0, 'fail': 0, 'timeout': 0, 'no_tests': 0, 'weak_tests': 0}; sub = {}; t0 = time.time(); B = 4000
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(its), B):
            batch = its[i:i + B]
            for r, res in zip(batch, ex.map(verify, batch)):
                c[res] += 1
                if res != 'pass': continue
                text = render(r); sub[r['subset']] = sub.get(r['subset'], 0) + 1
                W[hashlib.md5(text.encode()).digest()[0] & 1].add(text)
            print('CODE27', i + len(batch), json.dumps(c), f'{time.time() - t0:.0f}s', time.strftime('%H:%M:%S'), flush=True)
    out = {}
    for k, w in W.items():
        w._flush(); w._part(); out[f'w{k}'] = dict(w.st)
    json.dump(dict(out, exec=c, subsets=sub, sim_max=SIM), open(f'{D.OUT}/_stats27_code27_kod.json', 'w'), indent=1)
    print('DOMAIN code27_kod', json.dumps(out), json.dumps(c), flush=True)
    print('BUILD27_CODE_DONE', flush=True)
