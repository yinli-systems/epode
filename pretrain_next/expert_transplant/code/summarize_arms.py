#!/usr/bin/env python3
"""Arms table from train_text13_transplant log.jsonl files.
usage: summarize_arms.py RUN_DIR [RUN_DIR ...]   -> markdown + JSON on stdout
Per run: held-out BPB (mean of 7 domains, and clean mean without the reels-overlapping docs) at every val step and its change vs
step 0, per-domain BPB at the last val, training loss (mean of the last 5 log rows), max grad-norm, alpha / branch-relative-RMS /
gate usage trajectory, tok/s, peak memory, skipped steps.
Runs are grouped by name prefix before '_s' (seed) -> mean and spread (max - min) over seeds."""
import json, os, statistics, sys
from collections import defaultdict

runs = {}
for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(os.path.join(d, 'log.jsonl'))]
    tr = [r for r in rows if 'loss' in r and 'event' not in r]
    val = {r['step']: r for r in rows if r.get('event') == 'val'}
    tp = [(r['step'], r['tp']) for r in tr if 'tp' in r]
    v0 = val.get(0)
    runs[os.path.basename(d.rstrip('/'))] = dict(
        val={s: v['mean'] for s, v in sorted(val.items())}, clean={s: v.get('clean_mean') for s, v in sorted(val.items())},
        dval={s: round(v['mean'] - v0['mean'], 5) for s, v in sorted(val.items())} if v0 else {},
        dclean={s: round(v['clean_mean'] - v0['clean_mean'], 5) for s, v in sorted(val.items())} if v0 and 'clean_mean' in v0 else {},
        domains_last={k: round(x - v0['bpb'][k], 5) for k, x in val[max(val)]['bpb'].items()} if v0 else {},
        loss_last=round(statistics.mean([r['loss'] for r in tr[-5:]]), 4) if tr else None, max_gnorm=max((r['gnorm'] for r in tr), default=None),
        alpha=[(s, t['alpha']) for s, t in tp][::4] + ([(tp[-1][0], tp[-1][1]['alpha'])] if tp else []),
        rel_rms=[(s, t['branch_rel_rms']) for s, t in tp][::4] + ([(tp[-1][0], tp[-1][1]['branch_rel_rms'])] if tp else []),
        tok_any=[(s, t.get('tok_any')) for s, t in tp][::4], last_tp=tp[-1][1] if tp else None,
        tok_s=statistics.median([r['tok_s'] for r in tr[2:]] or [0]), peak_gib=max((r.get('peak_gib', 0) for r in tr), default=None),
        skipped=sum(1 for r in rows if r.get('event') == 'step_skipped'), last_step=tr[-1]['step'] if tr else 0)
groups = defaultdict(list)
for n in runs:
    groups[n.rsplit('_s', 1)[0] if '_s' in n else n].append(n)
print('| run | val BPB by step (Δ vs step 0) | clean Δ last | loss last | alpha last | branch/Saga-MoE RMS | tok_any | tok/s | peak GiB |')
print('|---|---|---|---|---|---|---|---|---|')
for n, o in runs.items():
    vs = ' '.join(f"{s}:{v:.5f}({o['dval'].get(s, 0):+.5f})" for s, v in o['val'].items())
    lt = o['last_tp'] or {}
    print(f"| {n} | {vs} | {list(o['dclean'].values())[-1] if o['dclean'] else ''} | {o['loss_last']} | {lt.get('alpha')} | {lt.get('branch_rel_rms')} | {lt.get('tok_any')} | {o['tok_s']:.0f} | {o['peak_gib']} |")
print('\n| arm | seeds | Δ val BPB last (mean) | spread | Δ clean last (mean) | spread |')
print('|---|---|---|---|---|---|')
summary = {}
for g, ns in groups.items():
    dv = [list(runs[n]['dval'].values())[-1] for n in ns if runs[n]['dval']]
    dc = [list(runs[n]['dclean'].values())[-1] for n in ns if runs[n]['dclean']]
    if dv:
        summary[g] = dict(seeds=len(ns), dval_mean=round(statistics.mean(dv), 5), dval_spread=round(max(dv) - min(dv), 5),
                          dclean_mean=round(statistics.mean(dc), 5) if dc else None, dclean_spread=round(max(dc) - min(dc), 5) if dc else None)
        print(f"| {g} | {len(ns)} | {summary[g]['dval_mean']:+.5f} | {summary[g]['dval_spread']:.5f} | {summary[g]['dclean_mean']} | {summary[g]['dclean_spread']} |")
print('\nJSON ' + json.dumps(dict(runs=runs, summary=summary)))
