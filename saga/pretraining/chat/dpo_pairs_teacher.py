#!/usr/bin/env python3
"""Pairs for prompts the Saga policy never solved (2026-11-22): chosen = the teacher reply (teacher_gen.py) that passes every
constraint (ifg_check), is not truncated / looping and has the best quality score (reward model - 3 x style penalty);
rejected = Saga's own GREEDY reply (on-policy: the behaviour IFEval measures). Prompts where no teacher reply passes are dropped.
usage: dpo_pairs_teacher.py TEACHER.jsonl PAIRS.jsonl [--rm http://127.0.0.1:8300]"""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ifg_check
from dpo_pairs import loops, rm_scores, LEAK
from style_rules import penalty
ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--rm', default='http://127.0.0.1:8300')
a = ap.parse_args(); st = collections.Counter()
with open(a.out, 'w') as fo:
    for l in open(a.inp):
        r = json.loads(l); u = r['user']; st['prompts'] += 1
        if any(isinstance(k, dict) and LEAK.search(str(k.get('prompt_to_repeat') or '')) for k in r['gt'][0]['kwargs']):
            st['skip_repeat_leak'] += 1; continue
        good = [t for t in r['teacher'] if not t['truncated'] and not loops(t['text']) and all(ifg_check.check(t['text'], r['gt'], u))]
        if not good: st['teacher_none'] += 1; continue
        sc = rm_scores(a.rm, u, [t['text'] for t in good])
        for t, v in zip(good, sc):
            t['score'] = v - 3.0 * penalty(u, t['text'], 'en', True)[0]
        ch = max(good, key=lambda t: t['score']); g = r['greedy']
        kind = 'teacher_vs_greedy_' + ('loop' if g['truncated'] or loops(g['text']) else 'fail')
        st['pairs'] += 1; st[kind] += 1
        fo.write(json.dumps({'id': r['id'], 'src': r['src'], 'n_cons': len(r['gt'][0]['instruction_id']), 'kind': kind,
                             'messages': [{'role': 'user', 'content': u}], 'chosen': ch['text'], 'rejected': g['text'],
                             'chosen_score': round(ch['score'], 3)}, ensure_ascii=False) + '\n')
print('DPO_PAIRS_TEACHER', json.dumps(dict(st)))
