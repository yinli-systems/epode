"""mid39 block 5: execution-verified code in two layouts kept in separate sets (2026-11-15).
Source: KodCode-V1 (MIT; GPT-4o solutions with pytest tests), shards given on the command line, rows with one function
(test_info), benchmark_similarity < 0.85, >= 3 test functions, 4-space indentation, no tabs; MBPP train / validation /
prompt problems (MBPP+ items are removed by decon39) with their own test_list.
Verification: solution + the row's tests (the "from solution import" line removed, a small pytest.raises / approx shim)
run in sandbox39 (numpy + stdlib, no network / spawning, rlimits, 10 s); a row is kept only when EVERY test function
passes.  Layouts:
  code_doc_m39   HumanEval docstring completion: imports + signature + docstring (question text + up to 2 '>>>'
                 examples taken from passing single-line asserts) followed by the 4-space body; nothing after the function
  code_mbpp_m39  lm-eval MBPP layout "You are an expert Python programmer, and here is your task: {text} Your code should
                 pass these tests:\n\n{3 asserts}\n[BEGIN]\n{code}\n[DONE]", 3 problems per document (3-shot shape)
usage: b5_m39.py <shard numbers comma-separated>"""
import os, sys, re, ast, json, random, textwrap, collections
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/opt/t18/weak')
from sandbox39 import run
from m39lib import finalize
R = random.Random(395); C = collections.Counter()
SHIM = r'''
class _Raises:
    def __init__(self, exc, match=None): self.exc = exc
    def __enter__(self): return self
    def __exit__(self, t, v, tb):
        if t is None: raise AssertionError("did not raise")
        return issubclass(t, self.exc)
class _Py:
    raises = staticmethod(lambda exc, *a, **k: _Raises(exc))
    approx = staticmethod(lambda x, rel=1e-6, abs=1e-12: _Approx(x, rel, abs))
class _Approx:
    def __init__(s, x, rel, ab): s.x, s.rel, s.ab = x, rel, ab
    def __eq__(s, o):
        try: return abs(o - s.x) <= max(s.rel * abs(s.x), s.ab)
        except TypeError: return all(_Approx(a, s.rel, s.ab) == b for a, b in zip(s.x, o)) and len(s.x) == len(o)
import sys as _sys; _sys.modules["pytest"] = _Py
'''
RUN = '\n_t = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]\nassert len(_t) >= 3, "few tests"\nfor _f in _t: _f()\nprint("ALL_PASS", len(_t))\n'
def prog(sol, test):
    test = re.sub(r'(?m)^\s*from\s+solution\s+import.*$|^\s*import\s+solution.*$', '', test)
    if re.search(r'@pytest\.(mark|fixture)|monkeypatch|capsys|tmp_path|tmpdir', test): return None
    return SHIM + '\n' + sol + '\n\n' + test + '\n' + RUN
def doc_layout(sol, fname, question, asserts):
    try: tree = ast.parse(sol)
    except SyntaxError: return None
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fname]
    if len(fn) != 1 or '\t' in sol: return None
    f = fn[0]; lines = sol.split('\n'); body = f.body
    if isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], 'value', None), ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body: return None
    head = '\n'.join(lines[:f.lineno - 1] + lines[f.lineno - 1:f.body[0].lineno - 1])          # imports / helpers + signature
    sig_end = head.rstrip()
    if not sig_end.endswith(':'): return None
    rest = '\n'.join(lines[body[0].lineno - 1:f.end_lineno])
    if any(l and not l.startswith('    ') for l in rest.split('\n')): return None
    q = textwrap.fill(' '.join(question.split()), 96)
    ex = ''.join(f"\n    >>> {c}\n    {v}" for c, v in asserts[:2])
    doc = '    """ ' + q.replace('\n', '\n    ') + ex + '\n    """\n'
    after = '\n'.join(lines[f.end_lineno:]).strip()
    if after: return None                                        # nothing may follow the function (HumanEval shape)
    return sig_end + '\n' + doc + rest.rstrip() + '\n'
PLACE = re.compile(r"(?im)your code here|your code goes here|(?-i:\bTODO\b)|write your code|implement this|^\s*#\s*\.\.\.\s*$")
def placeholder_body(sol, fname):
    """HumanEval audit 2026-11-15: 29-75 of 164 failures were placeholder bodies ("# Your code here", "# TODO", bare pass)"""
    if PLACE.search(sol): return 'placeholder_text'
    try: tree = ast.parse(sol)
    except SyntaxError: return 'syntax'
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            b = [x for x in n.body if not (isinstance(x, ast.Expr) and isinstance(getattr(x, 'value', None), ast.Constant) and isinstance(x.value.value, str))]
            if not b or all(isinstance(x, ast.Pass) or (isinstance(x, ast.Expr) and isinstance(getattr(x, 'value', None), ast.Constant) and x.value.value is Ellipsis) for x in b):
                return 'body_only_pass_or_ellipsis'
    return None
def has_return(sol, fname):
    try: tree = ast.parse(sol)
    except SyntaxError: return False
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == fname:
            return any(isinstance(x, (ast.Return, ast.Yield, ast.YieldFrom)) for x in ast.walk(n))
    return False
A1 = re.compile(r'^\s*assert\s+(\w+\(.*\))\s*==\s*(.+?)\s*(#.*)?$')
def _lit(src):
    try: ast.literal_eval(src); return True
    except Exception: return False
def asserts(test, fname):
    """v2: only asserts whose call arguments and expected value are pure literals (v1 copied lines such as
    f(nums, queries) == expected whose names are defined elsewhere in the pytest function)"""
    out = []
    for l in test.split('\n'):
        m = A1.match(l)
        if not (m and m.group(1).startswith(fname + '(') and len(l) < 200): continue
        try: call = ast.parse(m.group(1), mode='eval').body
        except SyntaxError: continue
        if not isinstance(call, ast.Call) or call.keywords and not all(_lit(ast.unparse(k.value)) for k in call.keywords): continue
        if all(_lit(ast.unparse(a)) for a in call.args) and _lit(m.group(2).strip()): out.append((m.group(1), m.group(2).strip()))
    return out
GMIN = float(os.environ.get('B5_GMIN', '0.3')); SUF = os.environ.get('B5_SUF', 'c')
BOLD = re.compile(r'\*\*(?=\S)([^*\n]+?)(?<=\S)\*\*')   # markdown bold only; Python ** operators stay
def kod(shards):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    rows = []
    for s in shards:
        p = hf_hub_download('KodCode/KodCode-V1', f'data/train-{s:05d}-of-00015.parquet', repo_type='dataset')
        for r in pq.read_table(p, columns=['question', 'solution', 'test', 'test_info', 'benchmark_similarity', 'subset', 'question_id', 'gpt_pass_percentage']).to_pylist():
            C['rows'] += 1
            if (r['gpt_pass_percentage'] or 0) < GMIN: C['gpt_pass_lt30pct_ambiguous_spec'] += 1; continue
            if '```' in r['question'] or re.search(r'(?m)^\s*#{1,6}\s', r['question']): C['markdown_question'] += 1; continue
            if not r['test_info'] or len(r['test_info']) != 1: C['not_one_function'] += 1; continue
            if (r['benchmark_similarity'] or 0) >= 0.85: C['benchmark_similar'] += 1; continue
            if len(r['solution']) > 4000 or len(r['test']) > 6000: C['too_long'] += 1; continue
            pr = prog(r['solution'], r['test'])
            if not pr: C['pytest_features'] += 1; continue
            rows.append((r, pr))
    from concurrent.futures import ThreadPoolExecutor
    cache = f'/opt/t18/weak/m39/kod_pass.jsonl'; known = {}
    if os.path.exists(cache):
        for l in open(cache): x = json.loads(l); known[x['id']] = x['ok']
    todo = [(r, p) for r, p in rows if r['question_id'] not in known]
    with ThreadPoolExecutor(48) as ex: res = list(ex.map(lambda x: run(x[1], 10), todo))
    with open(cache, 'a') as f:
        for (r, _), (ok_, _) in zip(todo, res): known[r['question_id']] = ok_; f.write(json.dumps({'id': r['question_id'], 'ok': ok_}) + '\n')
    ok = []
    for (r, _), passed in zip(rows, [known[r['question_id']] for r, _ in rows]):
        if passed: r['question'] = BOLD.sub(r'\1', r['question']); ok.append(r); C['pass'] += 1
        else: C['fail'] += 1
    return ok
def mbpp_rows():
    from decon39 import ld
    out = []
    for sp in ('train', 'validation', 'prompt'):
        for r in ld('google-research-datasets/mbpp', 'full', split=sp):
            p = r['code'] + '\n\n' + '\n'.join(r['test_list']) + '\nprint("ALL_PASS")\n'
            out.append((r, p))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as ex: res = list(ex.map(lambda x: run(x[1], 10), out))
    C['mbpp_in'] = len(out); keep = [r for (r, _), (ok, _) in zip(out, res) if ok]; C['mbpp_pass'] = len(keep)
    return keep
if __name__ == '__main__':
    shards = [int(x) for x in sys.argv[1].split(',')]
    ok = kod(shards); docs_doc = []; mb_items = []
    from decon39 import ld
    from m39lib import sim
    HE = {x['entry_point']: x['prompt'] for x in ld('openai/openai_humaneval', split='test')}
    for r in ok:
        fname = r['test_info'][0]['function_name']; asr = asserts(r['test'], fname)
        if fname in HE and sim(HE[fname], r['question'])[0] >= 0.5: C['humaneval_name_lookalike'] += 1; continue
        pb = placeholder_body(r['solution'], fname)
        if pb: C['reject_' + pb] += 1; continue
        if re.search(r'(?m)^\s*Solution:', r['question'] + '\n' + r['solution']): C['reject_solution_layout'] += 1; continue
        d = doc_layout(r['solution'], fname, r['question'], asr)
        if d and ('```' in d or re.search(r'(?m)^\s*Solution:', d)): C['reject_fence_or_solution_in_doc'] += 1; d = None
        if d:
            docs_doc.append({'text': d, 'qs': [r['question']]}); C['doc_layout'] += 1; C['doc_layout_with_return'] += has_return(r['solution'], fname)
        else: C['doc_layout_rejected'] += 1
        if len(asr) >= 3:
            mb_items.append((r['question'], [f'assert {c} == {v}' for c, v in asr[:3]], r['solution'].strip()))
    for r in mbpp_rows():
        if PLACE.search(r['code']) or placeholder_body(r['code'], ''): C['mbpp_reject_placeholder'] += 1; continue
        mb_items.append((r['text'], r['test_list'][:3], r['code'].strip().replace('\r', '')))
    R.shuffle(mb_items); docs_mb = []
    for i in range(0, len(mb_items) - 2, 3):
        g = mb_items[i:i + 3]
        t = '\n'.join(f"You are an expert Python programmer, and here is your task: {q.strip()} Your code should pass these tests:\n\n" + '\n'.join(ts) + f"\n[BEGIN]\n{c}\n[DONE]" for q, ts, c in g)
        docs_mb.append({'text': t, 'qs': [q for q, _, _ in g]})
    C['doc_layout_return_pct'] = round(100 * C['doc_layout_with_return'] / max(1, C['doc_layout']), 2)
    print('B5', json.dumps(dict(C)), flush=True)
    finalize('code_doc_m39' + SUF, docs_doc); finalize('code_mbpp_m39' + SUF, docs_mb)
    print('B5_DONE', flush=True)
