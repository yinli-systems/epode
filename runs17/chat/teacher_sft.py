#!/usr/bin/env python3
"""Verified instruction-following SFT data for Saga Chat SFT v2 (2026-11-22) from teacher_gen.py output.
A teacher reply is kept only if it passes EVERY constraint (ifg_check: lm-eval classes for IFEval ids, IFEvalG for IFTrain ids),
is not truncated, does not loop, is not empty and does not echo instruction text (repeat-prompt leak). Among passing replies the
one with the best quality score (Skywork-Reward-V2 via rm_server - 3 x style penalty; style penalty ignores length since the
constraints set the length) is written as a chat example. Prompts whose ground truth itself would reward the echo are dropped.
usage: teacher_sft.py 'TEACHER_GLOB' OUT.jsonl [--rm http://127.0.0.1:8300]"""
import argparse, collections, glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ifg_check
from dpo_pairs import loops, rm_scores, LEAK
from style_rules import penalty
ECHO = re.compile(r'do not say any(thing| words or characters) before|the request you need to repeat|your entire response should|'
                  r'answer with at least|answer with less than|wrap your entire response', re.I)
ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--rm', default='http://127.0.0.1:8300')
a = ap.parse_args(); st = collections.Counter(); byn = collections.defaultdict(collections.Counter)
with open(a.out, 'w') as fo:
    for path in sorted(glob.glob(a.inp)):
        for l in open(path):
            r = json.loads(l); u = r['user']; nc = len(r['gt'][0]['instruction_id']); st['prompts'] += 1; byn[nc]['prompts'] += 1
            if any(isinstance(k, dict) and LEAK.search(str(k.get('prompt_to_repeat') or '')) for k in r['gt'][0]['kwargs']):
                st['skip_gt_leak'] += 1; continue
            good = []
            for t in r['teacher']:
                x = t['text'].strip()
                if not x or t['truncated'] or loops(x): st['rep_trunc_loop'] += 1; continue
                if ECHO.search(x) and not ECHO.search(u.split('\n')[0] if 'repeat' in u.lower() else ''): st['rep_echo'] += 1; continue
                if all(ifg_check.check(x, r['gt'], u)): good.append(x)
                else: st['rep_fail'] += 1
            if not good: st['none'] += 1; continue
            good = list(dict.fromkeys(good))
            sc = rm_scores(a.rm, u, good)
            best = max(zip(good, sc), key=lambda z: z[1] - 3.0 * penalty(u, z[0], 'en', True)[0])
            fo.write(json.dumps({'id': 'tif-' + r['id'], 'src': 'teacher_if_' + r['src'], 'lang': 'en', 'n_cons': nc,
                                 'messages': [{'role': 'user', 'content': u}, {'role': 'assistant', 'content': best[0]}],
                                 'rm': round(best[1], 3)}, ensure_ascii=False) + '\n')
            st['kept'] += 1; byn[nc]['kept'] += 1
            if st['prompts'] % 2000 == 0: print('TEACHER_SFT progress', dict(st), flush=True)
print('TEACHER_SFT', json.dumps(dict(st)))
print('TEACHER_SFT_BY_N', {n: f"{b['kept']}/{b['prompts']}" for n, b in sorted(byn.items())})
