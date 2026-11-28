#!/usr/bin/env python3
"""Check 7 - HumanEval completions are real code, not a bare `pass` (CPU).

Background: the old K1 long-context stage (lc_train, 16k, theta_g 4e6) collapsed Saga HumanEval to 1.8 within 2000
steps: the answers were a bare `pass`. Score alone hides the cause; this check reads the samples of every pretraining /
mid-training checkpoint eval (fulleval7b gen output or any jsonl with a completion field).
Metric he_bare_pass = share of completions whose body (comments / docstring removed) is empty, `pass`, `...` or
`raise NotImplementedError`. nonreg_next.py treats it as lower-is-better.
usage: check_he_bare_pass.py SAMPLES.jsonl [--field completion] [--max 0.05]
"""
import argparse, json, re, sys

BARE = re.compile(r'^(pass|\.\.\.|raise NotImplementedError(\(.*\))?|return None)?$')


def body_lines(code):
    code = re.sub(r'("""|\'\'\')(.|\n)*?\1', '', code)
    return [l.strip() for l in code.split('\n') if l.strip() and not l.strip().startswith('#') and not l.strip().startswith('def ')]


def is_bare(code):
    lines = body_lines(code)
    return not lines or all(BARE.match(l) for l in lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('samples'); ap.add_argument('--field', default='completion'); ap.add_argument('--max', type=float, default=0.05)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.samples) if l.strip()]
    comp = [r.get(a.field) or r.get('response') or r.get('output') or '' for r in rows]
    bare = sum(map(is_bare, comp)); share = bare / max(1, len(comp))
    print(json.dumps(dict(samples=len(comp), bare=bare, he_bare_pass=round(100 * share, 2))))
    ok = share <= a.max
    print('CHECK_HE_BARE_PASS', 'OK' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
