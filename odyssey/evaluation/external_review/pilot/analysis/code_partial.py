"""Partial-credit view of pilot code generations (eval pod). For every completion: does prompt+completion compile, does
solve() run, and what fraction of the hidden tests + examples it passes. Each program runs in its own `python -I`
subprocess with CPU/memory limits, a 10 s wall timeout and an empty temp cwd.
Usage: python3 code_partial.py GEN.jsonl DATA_DIR OUT.jsonl
"""
import base64, json, os, subprocess, sys, tempfile, collections
gen, data_dir, out = sys.argv[1:4]
docs = {}
for lv in range(1, 7):
    for l in open(f'{data_dir}/code_L{lv}.jsonl'):
        d = json.loads(l); docs[d['id']] = d
RUNNER = r'''
import base64, copy, json, resource, sys
resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
src = sys.stdin.read()
cases = json.loads(open("cases.json").read())
g = {}
try:
    exec(compile(src, "cand", "exec"), g)
except SyntaxError:
    print(json.dumps({"compile": False})); sys.exit()
except Exception as e:
    print(json.dumps({"compile": True, "def_error": type(e).__name__})); sys.exit()
ok = 0; errs = {}
for c in cases:
    try:
        got = g["solve"](copy.deepcopy(c["input"]))
        if json.loads(json.dumps(got)) == c["expected"]: ok += 1
        else: errs["wrong"] = errs.get("wrong", 0) + 1
    except Exception as e:
        errs[type(e).__name__] = errs.get(type(e).__name__, 0) + 1
print(json.dumps({"compile": True, "passed": ok, "total": len(cases), "errors": errs}))
'''
rows = []
for l in open(gen):
    g = json.loads(l)
    if 'kind' in g:  # math rows
        continue
    d = docs[g['id']]
    test = d['test']
    b64 = test.split("b64decode('")[1].split("')")[0]
    prog = d['prompt'] + g['resp']
    with tempfile.TemporaryDirectory() as td:
        open(f'{td}/cases.json', 'w').write(base64.b64decode(b64).decode())
        try:
            p = subprocess.run([sys.executable, '-I', '-c', RUNNER], input=prog, capture_output=True, text=True,
                               timeout=10, cwd=td, env={'PATH': '/usr/bin:/bin'})
            res = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {'crash': p.stderr[-200:]}
        except subprocess.TimeoutExpired:
            res = {'timeout': True}
    res.update(id=g['id'], level=g['level'])
    rows.append(res)
with open(out, 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
by = collections.defaultdict(list)
for r in rows: by[r['level']].append(r)
for lv in sorted(by):
    rs = by[lv]
    comp = sum(1 for r in rs if r.get('compile')); full = sum(1 for r in rs if r.get('passed') == r.get('total'))
    frac = sum(r.get('passed', 0) / r['total'] for r in rs if r.get('total')) / len(rs)
    print(f'L{lv}: n={len(rs)} compiles={comp} all_pass={full} mean_test_pass={frac:.3f}')
allr = rows; print('overall mean test pass', round(sum(r.get('passed', 0) / r['total'] for r in allr if r.get('total')) / len(allr), 4),
      'errors', collections.Counter(k for r in allr for k in (r.get('errors') or {})).most_common(6))
