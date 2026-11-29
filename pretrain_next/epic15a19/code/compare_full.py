#!/usr/bin/env python3
"""epic15a19: full-size equal-token comparison against the baseline A2.46B tangent long400 (same data/seed/mix/batch/LR).
Also: resume equivalence (steps repeated after --resume vs. the continuous segment, per-step loss_full/gnorm_full/data_sha256).
usage: compare_full.py RUN_LOG [RUN_LOG...]"""
import json, sys, statistics
BASE = '/opt/pretrain_next/epic_long400_20261129/prepared/tangent_v1_long400_v5_024006/runs/tangent_long400_20261129/log.jsonl'
def load(p):
    ev = []
    for l in open(p):
        if l.startswith('{'):
            try: ev.append(json.loads(l))
            except Exception: pass
    return ev
def curve(ev):
    tr = {}; val = {}; aud = {}
    for e in ev:
        if e.get('event') == 'val': val[e['step']] = e
        elif e.get('event') == 'step_audit': aud.setdefault(e['step'], []).append(e)
        elif 'loss' in e and 'step' in e and e.get('event') is None: tr.setdefault(e['step'], []).append(e)
    return tr, val, aud
b_tr, b_val, _ = curve(load(BASE))
out = {}
for p in sys.argv[1:]:
    tr, val, aud = curve(load(p))
    rows = []
    for s in sorted(set(tr) & set(b_tr)):
        if s % 50 == 0:
            rows.append(dict(step=s, loss=tr[s][0]['loss'], base_loss=b_tr[s][0]['loss'], d=round(tr[s][0]['loss'] - b_tr[s][0]['loss'], 4),
                             gnorm=tr[s][0]['gnorm'], base_gnorm=b_tr[s][0]['gnorm'], cv=tr[s][0].get('cv_mean'), dead=tr[s][0].get('dead'),
                             epochs_fwedu=tr[s][0].get('epochs', {}).get('fwedu13'), base_epochs_fwedu=b_tr[s][0].get('epochs', {}).get('fwedu13'),
                             tok_s=tr[s][0]['tok_s'], base_tok_s=b_tr[s][0]['tok_s'], peak_gib=tr[s][0].get('peak_gib')))
    vrows = [dict(step=s, mean=val[s]['mean'], base_mean=b_val[s]['mean'], d=round(val[s]['mean'] - b_val[s]['mean'], 4),
                  bpb=val[s]['bpb'], base_bpb=b_val[s]['bpb']) for s in sorted(set(val) & set(b_val))]
    rep = {s: v for s, v in aud.items() if len(v) > 1}
    resume = [dict(step=s, loss=[x['loss_full'] for x in v], gnorm=[x['gnorm_full'] for x in v],
                   same_data=len({x['data_sha256'] for x in v}) == 1,
                   loss_absdiff=abs(v[0]['loss_full'] - v[-1]['loss_full']),
                   gnorm_reldiff=abs(v[0]['gnorm_full'] - v[-1]['gnorm_full']) / max(v[0]['gnorm_full'], 1e-12)) for s, v in sorted(rep.items())]
    tok = [r['tok_s'] for r in rows if r['step'] >= 50]
    out[p] = dict(train=rows, val=vrows, resume_repeated_steps=resume,
                  resume_max_loss_absdiff=max((r['loss_absdiff'] for r in resume), default=None),
                  resume_max_gnorm_reldiff=max((r['gnorm_reldiff'] for r in resume), default=None),
                  resume_all_same_data=all(r['same_data'] for r in resume) if resume else None,
                  tok_s_median=statistics.median(tok) if tok else None)
print(json.dumps(out, indent=1))
