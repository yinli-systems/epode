#!/usr/bin/env python3
"""Execution-verified code tracing data (v19): CRUXEval-style output and input prediction built by RUNNING functions.

Source: KodCode-V1 solutions (each passed its unit tests), no filter flag, benchmark similarity < 0.75. A solution is used when it
is one short top-level function (<= 30 lines) that imports nothing outside a small whitelist and uses no file, process,
network or reflection names. The calls are the literal-argument calls found in its tests. Each (function, call) runs in
its own Python subprocess (-I -S, empty environment, CPU and memory limits, temporary working directory); the output
that is written into the data is the repr of what the function actually returned, so every item is true by execution.
The function is renamed f, as in CRUXEval.

Domains: exec19_out / exec19_in (lm-eval CRUXEval layouts of build_bench17c.py), exec19_py (plain Python: the function
followed by assert lines). Decontamination against CRUXEval, HumanEval, MBPP, LiveCodeBench ... is the Writer's.
usage: exec19.py [--limit N] [--workers 16]
"""
import argparse, ast, collections, json, os, random, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data19 as D
from build19 import parquet_rows

OK_IMPORTS = {'math', 'collections', 'itertools', 'heapq', 'bisect', 'functools', 're', 'string', 'typing', 'operator', 'fractions', 'decimal'}
BAD_NAMES = {'open', 'exec', 'eval', 'compile', '__import__', 'input', 'globals', 'locals', 'getattr', 'setattr', 'delattr', 'vars', 'breakpoint',
             'os', 'sys', 'subprocess', 'socket', 'shutil', 'pathlib', 'importlib', 'ctypes', 'threading', 'multiprocessing', 'signal', 'random', 'time'}
RUNNER = r'''
import resource, sys, json
resource.setrlimit(resource.RLIMIT_CPU, (2, 2)); resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20)); resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
job = json.loads(sys.stdin.read()); ns = {}
exec(job["code"], ns); out = []
for call in job["calls"]:
    try:
        r = repr(eval(call, ns)); out.append(r if len(r) <= 200 else None)
    except BaseException:
        out.append(None)
print("\n" + json.dumps(out))
'''


def usable(code, name):
    try: tree = ast.parse(code)
    except Exception: return False
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1 or funcs[0].name != name or code.count('\n') > 30: return False
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name.split('.')[0] for a in n.names] if isinstance(n, ast.Import) else [(n.module or '').split('.')[0]]
            if any(m not in OK_IMPORTS for m in mods): return False
        if isinstance(n, ast.Name) and n.id in BAD_NAMES: return False
        if isinstance(n, ast.Attribute) and n.attr.startswith('__'): return False
        if isinstance(n, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef, ast.Try, ast.With, ast.Yield, ast.YieldFrom, ast.Lambda)): return False
    return any(isinstance(n, ast.Return) for n in ast.walk(funcs[0]))


def calls_of(test, name):
    """Literal-argument calls of `name` in the test file, as source text of the argument list."""
    out = []
    try: tree = ast.parse(test)
    except Exception: return out
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name and not n.keywords:
            try:
                for a in n.args: ast.literal_eval(a)
            except Exception: continue
            s = ', '.join(ast.unparse(a) for a in n.args)
            if 0 < len(s) <= 160 and s not in out: out.append(s)
    return out[:6]


def run(job):
    code, name, calls = job
    try:
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, '-I', '-S', '-c', RUNNER], input=json.dumps(dict(code=code, calls=[f'{name}({c})' for c in calls])),
                               capture_output=True, text=True, timeout=10, cwd=d, env={})
        res = json.loads(p.stdout.strip().split('\n')[-1])
    except Exception:
        return None
    return [(c, r) for c, r in zip(calls, res) if r is not None and 'object at 0x' not in r]


def clean(code, name):
    """Function renamed f, docstring and comments removed (CRUXEval functions have neither)."""
    tree = ast.parse(code)
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            if n.name == name: n.name = 'f'
            if n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], 'value', None), ast.Constant) and isinstance(n.body[0].value.value, str) and len(n.body) > 1:
                n.body = n.body[1:]
        if isinstance(n, ast.Name) and n.id == name: n.id = 'f'
    return ast.unparse(tree)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args(); st = collections.Counter(); jobs = []
    for i, r in enumerate(parquet_rows(f'{D.RAW}/kodcode/data/*.parquet', ['solution', 'test', 'test_info', 'benchmark_similarity', 'filter_reason'])):
        if a.limit and i >= a.limit: break
        st['seen'] += 1
        if (r.get('filter_reason') or '').strip() or (r.get('benchmark_similarity') or 0) >= 0.75: st['flagged_or_similar_to_benchmark'] += 1; continue
        ti = r.get('test_info') or []
        if len(ti) != 1: st['not_one_function'] += 1; continue
        name, code = ti[0]['function_name'], (r['solution'] or '').strip()
        if not usable(code, name): st['not_usable'] += 1; continue
        calls = calls_of(r['test'] or '', name)
        if not calls: st['no_literal_calls'] += 1; continue
        try: jobs.append((clean(code, name), 'f', calls))
        except Exception: st['not_usable'] += 1
    print(f'EXEC19 jobs {len(jobs)} of {st["seen"]}', flush=True)
    rng = random.Random(1915); outs, ins, py = [], [], []
    with ThreadPoolExecutor(a.workers) as ex:
        for (code, _, _), res in zip(jobs, ex.map(run, jobs)):
            if not res: st['no_result'] += 1; continue
            st['functions'] += 1; st['calls'] += len(res)
            c, r = rng.choice(res); outs.append(f"[PYTHON]\n{code}\nassert f({c}) == ??\n[/PYTHON] \n[ANSWER]\nassert f({c}) == {r}\n[/ANSWER]")
            c, r = rng.choice(res); ins.append(f"[PYTHON]\n{code}\nassert f(??) == {r}\n[/PYTHON] \n[ANSWER]\nassert f({c}) == {r}\n[/ANSWER]")
            py.append(code + '\n\n' + '\n'.join(f'assert f({c}) == {r}' for c, r in res))
    decon = D.Decon()
    for dom, items, k in (('exec19_out', outs, 3), ('exec19_in', ins, 3), ('exec19_py', py, 1)):
        rng.shuffle(items); w = D.Writer(dom, decon)
        for t in D.grouped(items, k): w.add(t)
        w.close(dict(st) if dom == 'exec19_out' else None)
    print('EXEC19_DONE', flush=True)


if __name__ == '__main__':
    main()
