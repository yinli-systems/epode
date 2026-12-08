"""Sampled answer-correctness judge for math15_sol_f36 (B_omi2, B_openr1), 2026-11-15.
400 random KEPT documents per source file (flags == 0 from math36), DeepSeek-chat at temperature 0 sees problem and
solution, must first solve the problem itself, then report JSON {own_answer, solution_final_answer, final_correct,
reasoning_valid, issue}.  Rates with Wilson 95% intervals.  Threshold (set before the run): a file is accepted when the
wrong-final-answer rate is <= 5% and its 95% upper bound <= 8%; 5-10% = usable at a reduced share; > 10% = rejected
(the 7B audit excluded sets at 26-82% wrong)."""
import os, sys, json, random, re, math
sys.path.insert(0, '/opt/t18/weak')
import numpy as np
from decon36 import TOK
from ds39 import chat, spent
from math36 import docs, split
W = '/opt/t18/weak/m39'; OUTF = f'{W}/math15_judge.jsonl'
PROMPT = """You are checking a worked solution to a math problem for a training dataset.
First solve the problem yourself, carefully and briefly. Then compare with the given solution.
Return ONLY a JSON object with keys:
"own_answer": your final answer (string),
"solution_final_answer": the final answer the given solution states (string, "" if none),
"final_correct": true if the given solution's final answer is mathematically correct (equivalent forms count as correct),
"reasoning_valid": true if the solution's reasoning has no substantive error (minor wording or formatting does not count),
"issue": a short description of the main error, or "".

PROBLEM:
{p}

GIVEN SOLUTION:
{s}"""
def wilson(k, n, z=1.96):
    if not n: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)
def main(n_per=400):
    from concurrent.futures import ThreadPoolExecutor
    rng = random.Random(3915); jobs = []
    for name in ('B_omi2', 'B_openr1'):
        D = docs(f'/workspace/kf_data36/in/math15_sol/{name}.u16'); fl = np.load(f'/opt/t18/weak/math36/{name}_flags.npy')
        ix = [i for i in range(len(D)) if fl[i] == 0]
        for i in rng.sample(ix, n_per):
            p, s = split(TOK.decode(D[i].tolist())); jobs.append((name, i, p[:4000], s[:6000]))
    def one(j):
        name, i, p, s = j
        r = chat([{'role': 'user', 'content': PROMPT.format(p=p, s=s)}], f'math15_judge_{name}', max_tokens=1500, json_mode=True)
        try: v = json.loads(r)
        except Exception: v = {'parse_error': True}
        return {'file': name, 'doc': i, **v}
    with ThreadPoolExecutor(8) as ex: R = list(ex.map(one, jobs))
    with open(OUTF, 'w') as f:
        for r in R: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    rep = {}
    for name in ('B_omi2', 'B_openr1'):
        rr = [r for r in R if r['file'] == name and 'final_correct' in r]; n = len(rr)
        wf = sum(not r['final_correct'] for r in rr); wr = sum(not r.get('reasoning_valid', True) for r in rr)
        lo, hi = wilson(wf, n); lo2, hi2 = wilson(wr, n)
        verdict = 'accept' if wf / max(1, n) <= 0.05 and hi <= 0.08 else ('reduced share' if wf / max(1, n) <= 0.10 else 'reject')
        rep[name] = {'judged': n, 'parse_errors': sum(1 for r in R if r['file'] == name and 'final_correct' not in r),
                     'wrong_final_pct': round(100 * wf / max(1, n), 2), 'wrong_final_ci95': [round(100 * lo, 1), round(100 * hi, 1)],
                     'reasoning_flaw_pct': round(100 * wr / max(1, n), 2), 'reasoning_flaw_ci95': [round(100 * lo2, 1), round(100 * hi2, 1)],
                     'verdict': verdict, 'wrong_examples': [r.get('issue', '')[:200] for r in rr if not r['final_correct']][:6]}
    json.dump(rep, open(f'{W}/math15_judge_report.json', 'w'), indent=1, ensure_ascii=False)
    print('JUDGE', json.dumps(rep, ensure_ascii=False), 'spent $%.3f' % spent(), flush=True)
if __name__ == '__main__':
    main()
