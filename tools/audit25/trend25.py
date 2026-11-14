#!/usr/bin/env python3
"""Read-only trend summary of the 7B trainer log: 500-step windows since 14,000 and all validation events."""
import json, statistics as st, collections
W = collections.OrderedDict(); val = {}; late = collections.Counter(); paced = collections.Counter()
for l in open('/opt/keyframe-v12-20261106/runs7b/main/log.jsonl'):
    try: d = json.loads(l)
    except Exception: continue
    ev = d.get('event')
    if ev == 'val': val[d['step']] = (d['mean'], d['bpb']); continue
    if ev == 'outer18_late' and d.get('round', 0) >= 0: late[(d.get('step') or 0) // 500 * 500] += 1
    if ev == 'outer18_paced': paced[d['step'] // 500 * 500] += 1
    if 'loss' in d and 'step' in d and d['step'] >= 14000:
        W.setdefault(d['step'] // 500 * 500, []).append(d)
print('win     n  loss_mean loss_p10 loss_p90 gnorm_med router_cv cv_mean tok_s_med  lr')
for w, rows in W.items():
    L = sorted(r['loss'] for r in rows); G = [r['gnorm'] for r in rows]
    R = [r.get('router_cv', 0) for r in rows]; C = [r.get('cv_mean', 0) for r in rows]; T = [r.get('tok_s', 0) for r in rows]
    print(f"{w:6d} {len(rows):3d}  {st.mean(L):.4f}   {L[len(L)//10]:.4f}   {L[9*len(L)//10]:.4f}   {st.median(G):.3f}    {st.mean(R):.3f}   {st.mean(C):.3f}  {st.median(T):8.0f}  {rows[-1].get('lr', 0):.3e}")
print('-- val: step mean | math code_py code_doc wiki_en edu_en math_web wiki_zh')
for s in sorted(val):
    if s < 14000: continue
    m, b = val[s]
    print(s, round(m, 4), '|', *(b.get(k) for k in ('math', 'code_py', 'code_doc', 'wiki_en', 'edu_en', 'math_web', 'wiki_zh')))
