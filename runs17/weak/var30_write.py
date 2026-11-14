#!/usr/bin/env python3
"""var30: GSM8K-train variants written by haiku (add one condition, add two conditions, tempting same-unit distractor)
that passed var30_check.py (program == answer, every written equation re-computes, conditions change the answer,
distractors keep the gold answer and their number is in no equation, no self-correction).  One item per document,
GSM8K layout ending in "#### N"; decon30 (13-gram + question-level vs MMLU / MMLU-Pro / ARC / GSM8K / GSM-Symbolic /
GSM-Plus).  Halves by text-hash parity.
usage: KF19_ROOT=/opt/t18/weak/var30 var30_write.py <kept.json>"""
import os, sys, json, random, collections
sys.path.insert(0, '/opt/keyframe-v12-20261106'); sys.path.insert(0, '/opt/t18/weak')
from decon30 import Decon30, norm
from reason30 import W2
def fmt_ans(a):
    v = float(str(a).replace(',', ''))
    return str(int(v)) if v == int(v) else ('%.6f' % v).rstrip('0').rstrip('.')
def main():
    K = json.load(open(sys.argv[1])); rng = random.Random(30); rng.shuffle(K)
    dec = Decon30(); W = W2('var30', dec); seen = set(); c = collections.Counter()
    for r in K:
        k = norm(r['question'])
        if k in seen: c['dup_question'] += 1; continue
        seen.add(k); c['type_' + r['type']] += 1
        W.add(f"Question: {r['question'].strip()}\nAnswer: {r['solution'].strip()}\n#### {fmt_ans(r['answer'])}")
    W.close(dict(c))
    print('BUILD30_DONE', flush=True)
if __name__ == '__main__':
    main()
