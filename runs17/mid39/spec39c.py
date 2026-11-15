"""spec39c: rebuild of the two Specialized-v1.1 code configs (2026-11-15), replacing spec_codeconcepts_m39 and
spec_unconditionalalgorithmic_m39, which lost every Python ** operator (spec39 stripped "**" as markdown bold).
  spec_codeconcepts_m39b             raw text (nothing stripped); must parse as Python, must carry >= 1 doctest, and
                                     doctest.testmod() must pass with 0 failures in sandbox39 (numpy+stdlib, no network,
                                     rlimits, 10 s)
  spec_unconditionalalgorithmic_m39b problem + explanation + one ```python solution; the solution must parse, read stdin,
                                     and reproduce EVERY worked example of the statement (Input / Output pairs found in the
                                     text) in the sandbox; function-only problems without runnable examples are dropped.
                                     Written as a plain .py module (statement as a docstring, then the program, no fences),
                                     like rstar_m39; markdown bold removed only outside code
usage: spec39c.py <rows per config>"""
import os, sys, re, ast, json, collections
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/opt/t18/weak')
from m39lib import finalize
from sandbox39 import run
from rstar_m39 import run_io
from concurrent.futures import ThreadPoolExecutor
BAD = re.compile(r'<think>|</think>|^\s*(User|Assistant|System)\s*:|<\|', re.M)
PLACE = re.compile(r"(?im)your code here|your code goes here|(?-i:\bTODO\b)|write your code|implement this|^\s*#\s*\.\.\.\s*$")
BOLD = re.compile(r'\*\*(?=\S)([^*\n]+?)(?<=\S)\*\*')
FENCE = re.compile(r'```[^\n]*\n(.*?)```', re.S)
def rows(cfg, N):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, HfApi
    fs = sorted(f.path for f in HfApi().list_repo_tree('nvidia/Nemotron-Pretraining-Specialized-v1.1', repo_type='dataset', path_in_repo=f'Nemotron-Pretraining-{cfg}') if f.path.endswith('.parquet'))
    return pq.read_table(hf_hub_download('nvidia/Nemotron-Pretraining-Specialized-v1.1', fs[0], repo_type='dataset'), columns=['text']).slice(0, N).column('text').to_pylist()
def concepts(N):
    C = collections.Counter(); cand = []
    for x in rows('Code-Concepts', N):
        C['rows'] += 1
        if not x or BAD.search(x): C['chat_markup'] += 1; continue
        x = x.strip()
        if PLACE.search(x): C['placeholder'] += 1; continue
        try: ast.parse(x)
        except Exception: C['not_python'] += 1; continue
        if '>>> ' not in x: C['no_doctest'] += 1; continue
        cand.append(x)
    prog = lambda x: x + "\n\nif __name__ == '__main__':\n    import doctest as _dt, sys as _s\n    _f, _t = _dt.testmod()\n    _s.exit(1 if _f or not _t else 0)\n"
    with ThreadPoolExecutor(48) as ex: R = list(ex.map(lambda x: run(prog(x), 10)[0], cand))
    keep = [x for x, k in zip(cand, R) if k]; C['doctest_run'] = len(cand); C['doctest_pass'] = len(keep)
    print('SPEC39C concepts', json.dumps(dict(C)), flush=True)
    finalize('spec_codeconcepts_m39b', [{'text': x, 'qs': []} for x in keep])
def examples(prose):
    """worked examples: a fence holding 'Input' ... 'Output' lines, or an 'Input' heading + fence then an 'Output' heading + fence"""
    ex = []
    for b in FENCE.findall(prose):
        m = re.match(r'(?s)\s*Input:?[ \t]*\n?(.*?)\n\s*Output:?[ \t]*\n?(.*?)\s*(?:\n\s*Explanation.*)?$', b)
        if m: ex.append((m.group(1).strip() + '\n', m.group(2).strip()))
    if not ex:
        for m in re.finditer(r'(?si)(?:^|\n)[^\n]*\binput\b[^\n]*\n\s*```[^\n]*\n(.*?)```\s*\n[^\n]*\boutput\b[^\n]*\n\s*```[^\n]*\n(.*?)```', prose):
            ex.append((m.group(1).strip() + '\n', m.group(2).strip()))
    return ex
def algorithmic(N):
    C = collections.Counter(); cand = []
    for x in rows('Unconditional-Algorithmic', N):
        C['rows'] += 1
        if not x or BAD.search(x): C['chat_markup'] += 1; continue
        py = list(re.finditer(r'```python[^\n]*\n(.*?)```', x, re.S))
        if len(py) != 1: C['not_one_python_block'] += 1; continue
        code = py[0].group(1).strip(); prose = (x[:py[0].start()] + x[py[0].end():]).strip()
        if PLACE.search(code): C['placeholder'] += 1; continue
        try: ast.parse(code)
        except Exception: C['not_python'] += 1; continue
        if not re.search(r'sys\.stdin|input\(', code): C['function_only'] += 1; continue
        ex = examples(x[:py[0].start()])
        if not ex: C['no_example_found'] += 1; continue
        cand.append((prose, code, ex))
    with ThreadPoolExecutor(48) as exr: R = list(exr.map(lambda c: run_io(c[1], [i for i, _ in c[2]], [o for _, o in c[2]]), cand))
    C['example_run'] = len(cand); C['example_pass'] = sum(R); docs = []
    for (prose, code, ex), k in zip(cand, R):
        if not k: continue
        parts = re.split(r'(```[^\n]*\n.*?```)', prose, flags=re.S)
        prose = ''.join(FENCE.sub(lambda m: m.group(1).rstrip() + '\n', p) if p.startswith('```') else BOLD.sub(r'\1', p) for p in parts)
        prose = re.sub(r'\n-{3,}\s*\n', '\n\n', prose).strip()
        prose = re.sub(r'(?m)^\s*Solution \(Python 3\)\s*$', '', prose).strip()
        if '"""' in prose or re.search(r'(?m)^\s*Solution:', prose): C['reject_layout'] += 1; continue
        docs.append({'text': f'r"""\n{prose}\n"""\n\n{code}\n', 'qs': []})
    C['docs'] = len(docs)
    print('SPEC39C algorithmic', json.dumps(dict(C)), flush=True)
    finalize('spec_unconditionalalgorithmic_m39b', docs)
if __name__ == '__main__':
    N = int(sys.argv[1])
    if len(sys.argv) < 3 or sys.argv[2] != 'alg': concepts(N)
    algorithmic(N)
    print('SPEC39C_DONE', flush=True)
