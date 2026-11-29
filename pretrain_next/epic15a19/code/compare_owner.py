#!/usr/bin/env python3
"""epic15a19: owner/QuACK-stack run vs generic-stack reference run (same cfg/data/seed/batch), steps 1..N.
Numerics gate (owner admission policy): identical data_sha256, |loss_full diff| <= 1e-3, gnorm_full rel diff <= 2% (steps 1..30).
Speed: tok_s at the logged 10/20/30 windows; median. usage: compare_owner.py REF_LOG RUN_LOG [RUN_LOG...]"""
import json, sys, statistics
def ld(p):
    aud, tr = {}, {}
    for l in open(p):
        if not l.startswith('{'): continue
        try: e = json.loads(l)
        except Exception: continue
        if e.get('event') == 'step_audit': aud[e['step']] = e
        elif 'loss' in e and 'step' in e and e.get('event') is None: tr[e['step']] = e
    return aud, tr
ra, rt = ld(sys.argv[1]); out = {}
for p in sys.argv[2:]:
    a, t = ld(p); common = sorted(set(a) & set(ra))
    rows = [dict(step=s, same_data=a[s]['data_sha256'] == ra[s]['data_sha256'], loss_abs=abs(a[s]['loss_full'] - ra[s]['loss_full']),
                 gnorm_rel=abs(a[s]['gnorm_full'] - ra[s]['gnorm_full']) / max(ra[s]['gnorm_full'], 1e-12)) for s in common]
    tok = {s: t[s]['tok_s'] for s in sorted(t)}
    o = dict(steps_compared=len(rows), all_same_data=all(r['same_data'] for r in rows) if rows else None,
             max_loss_abs=max((r['loss_abs'] for r in rows), default=None), max_gnorm_rel=max((r['gnorm_rel'] for r in rows), default=None),
             tok_s_windows=tok, tok_s_median_10plus=statistics.median([v for s, v in tok.items() if s >= 10]) if tok else None,
             ref_tok_s_windows={s: rt[s]['tok_s'] for s in sorted(rt)}, peak_gib=max((v.get('peak_gib', 0) for v in t.values()), default=None),
             last_loss=t[max(t)]['loss'] if t else None)
    o['numerics_passed'] = bool(rows) and o['all_same_data'] and o['max_loss_abs'] <= 1e-3 and o['max_gnorm_rel'] <= 0.02
    out[p] = o
print(json.dumps(out, indent=1))
