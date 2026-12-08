# Same generations, base tests vs plus tests (2026-11-21). lm-eval's mbpp_plus scores the 378 MBPP+ problems with the
# three base asserts (test_list) only; this runs every generation against (A) exactly what lm-eval runs (generation +
# test_list, no test_imports), (B) the MBPP+ plus tests (field `test`, evalplus inputs), and the canonical solutions
# through both (positive control). Rows are split by origin: MBPP test split (task_id 11-510) vs train/validation/prompt.
# usage: mbpp_plus_check.py samples.jsonl out.json
import json, os, resource, subprocess, sys, tempfile, concurrent.futures as cf
import datasets
D = {i: r for i, r in enumerate(datasets.load_dataset('evalplus/mbppplus', split='test'))}
S = {}
for l in open(sys.argv[1]):
    x = json.loads(l)
    try: g = json.loads(x['resps'])[0][0]
    except Exception: g = json.loads(x['filtered'])[0] if x.get('filtered', '').startswith('[') else None
    S[x['doc_id']] = (g, float(x['pass_at_1']))
def lim():
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (60, 60)); os.setsid()
def run(prog, t):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'p.py'); open(p, 'w').write(prog)
        try:
            r = subprocess.run([sys.executable, '-I', p], cwd=d, capture_output=True, timeout=t, preexec_fn=lim)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False
def job(i):
    r = D[i]; g, lm = S[i]
    base = lambda code: code + '\n' + '\n'.join(r['test_list']) + '\n'
    plus = lambda code: '\n'.join(r['test_imports']) + '\n' + code + '\n' + r['test'] + '\n'
    return dict(i=i, task_id=r['task_id'], test_split=11 <= r['task_id'] <= 510, lmeval=lm,
                gen_base=run(base(g), 20) if g is not None else False, gen_plus=run(plus(g), 120) if g is not None else False,
                ref_base=run('\n'.join(r['test_imports']) + '\n' + base(r['code']), 20), ref_plus=run(plus(r['code']), 120))
with cf.ThreadPoolExecutor(96) as ex:
    R = list(ex.map(job, sorted(S)))
def pct(rows, k): return round(100 * sum(x[k] for x in rows) / max(1, len(rows)), 2)
out = {}
for name, rows in (('all 378', R), ('MBPP test split (224)', [x for x in R if x['test_split']]), ('MBPP train/val/prompt splits (154)', [x for x in R if not x['test_split']])):
    out[name] = dict(n=len(rows), lmeval_pass=pct(rows, 'lmeval'), base_tests=pct(rows, 'gen_base'), plus_tests=pct(rows, 'gen_plus'),
                     ref_base=pct(rows, 'ref_base'), ref_plus=pct(rows, 'ref_plus'),
                     plus_pass_but_base_fail=sum(1 for x in rows if x['gen_plus'] and not x['gen_base']),
                     lmeval_vs_base_disagree=sum(1 for x in rows if bool(x['lmeval']) != x['gen_base']))
    print(name, json.dumps(out[name]), flush=True)
json.dump(dict(summary=out, rows=R), open(sys.argv[2], 'w'), indent=1)
