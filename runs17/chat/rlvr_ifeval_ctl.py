#!/usr/bin/env python3
"""Positive control of rlvr_ifeval.check: on lm-eval IFEval sample files, our per-instruction verdicts (same instruction class,
the doc's kwargs) must equal lm-eval's recorded inst_level_strict_acc for >= 99.5% of instructions.
usage: rlvr_ifeval_ctl.py samples_ifeval_*.jsonl"""
import json, sys
sys.path.insert(0, __import__('os').path.dirname(__file__))
import rlvr_ifeval
n = ok = 0
for l in open(sys.argv[1]):
    r = json.loads(l); d = r['doc']; resp = r['resps'][0][0] if isinstance(r['resps'][0], list) else r['resps'][0]
    for iid, kw, ref in zip(d['instruction_id_list'], d['kwargs'], r['inst_level_strict_acc']):
        kw = {k: v for k, v in kw.items() if v is not None}
        mine = rlvr_ifeval.check(resp, {'id': iid, 'kw': kw, 'prompt': d['prompt']})
        n += 1; ok += (mine == ref)
print(f'RLVR_CHECK_CONTROL {ok}/{n} = {100 * ok / n:.2f}%', 'OK' if ok >= 0.995 * n else 'FAIL')
