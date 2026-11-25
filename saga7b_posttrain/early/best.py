"""Pick the best evaluated checkpoint by a composite score. usage: best.py NAME... -> prints 'name ckpt score' (best first)"""
import json, sys, glob
def J(n):
    try: return json.load(open(f'/opt/saga_loop/eval/{n}/summary.json'))
    except Exception: return None
def comp(r):
    g = lambda k: r.get(k) or 0
    return (g('avg8') + 0.5 * g('gsm8k_cot:exact_match:strict-match') + 0.3 * g('humaneval:pass@1:create_test') + 0.3 * g('mbpp:pass_at_1:none')
            + 0.5 * g('if_ps') + 5 * g('judge') + 0.2 * g('niah_mean') + 0.2 * g('mdqa_mean') - 2 * g('loop') - 4 * g('stress_loop') + 3 * g('judge3') - 0.1 * g('template') + 0.3 * g('math500') + 0.3 * g('cmmlu') + 0.2 * g('mmlu') - 0.5 * g('signoff') - 0.3 * g('endq') + (0.5 * (g('sem_all') - 60) if r.get('sem_all') else 0))
CK = {'deep_frontier_v2': '/opt/saga_deep_p2/runs/deep_frontier_v2/step_000160.pt'}
res = []
for n in sys.argv[1:]:
    r = J(n)
    if not r or 'judge' not in r: continue
    ck = CK.get(n) or sorted(glob.glob(f'/opt/saga_loop/runs/{n}/step_*.pt'))[-1]
    res.append((comp(r), n, ck))
for s, n, ck in sorted(res, reverse=True): print(n, ck, round(s, 2))
