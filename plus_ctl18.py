#!/usr/bin/env python3
"""Positive control for eval18's HumanEval+ / MBPP+ harness: the datasets' own canonical solutions, run exactly the way
eval18 runs model code (same test strings, same pt_exec sandbox), must pass. usage: plus_ctl18.py [--n 40]"""
import argparse, json, multiprocessing as mp, sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf17load import ld
import pt_exec


def run(rows):
    with mp.get_context('spawn').Pool(8) as pool:
        return pool.map(pt_exec.run, [json.dumps(r) for r in rows])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=40); a = ap.parse_args()
    from eval18 import he_rows, mbpp_rows                     # exactly the rows eval18 scores
    base = {r['task_id']: r for r in ld('openai/openai_humaneval', None, 'test')}
    plus = {r['task_id']: r for r in ld('evalplus/humanevalplus', None, 'test')}
    ids = sorted(base, key=lambda t: int(t.split('/')[1]))[::4][:a.n]
    rb, _ = he_rows(ids, base, plus, [base[t]['prompt'] + base[t]['canonical_solution'] for t in ids])
    _, rp = he_rows(ids, base, plus, [plus[t]['prompt'] + plus[t]['canonical_solution'] for t in ids])   # EvalPlus fixed some canonical solutions
    docs = list(ld('evalplus/mbppplus', None, 'test'))[::8][:a.n]
    mb, mp_ = mbpp_rows(docs, [d['code'] for d in docs])
    bad = 0
    for name, rows in (('humaneval base', rb), ('humaneval_plus', rp), ('mbpp base', mb), ('mbpp_plus', mp_)):
        res = run([dict(r, why=True) for r in rows]); st = collections.Counter(s.split(':')[0] for _, s in res)
        print(f'CTL {name}: canonical solutions {len(rows)}: {dict(st)}', flush=True); bad += len(rows) - st['pass']
        for u, s in res:
            if s != 'pass':
                print('   first failure', u, s[:220]); break
    print('PLUS_CTL_DONE failures:', bad)


if __name__ == '__main__':          # spawn workers re-import this file
    main()
