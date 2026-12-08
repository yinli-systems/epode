#!/usr/bin/env python3
"""epic15a19: proxy comparison table: equal tokens (step 1000 stable, step 2000 decayed endpoint) and equal-GPU-time projection.
Equal-time: tokens ratio r = full-size tok/s(candidate)/tok/s(base) (measured, results/tp1_summary.json).
Projected BPB(candidate, same GPU time as base at step S) = BPB_cand(S) + slope_cand * ln(r), slope from the candidate's own
stable-phase val curve between steps 1200 and 1600 (latest stable-LR points; decay starts at 1600) (dBPB/dln tokens). Estimate, not a measurement."""
import json, math, sys
W = '/opt/pretrain_next/epic15a19_20261129'
px = json.load(open(sys.argv[1])); tp = json.load(open(f'{W}/results/tp1_summary.json'))
full = {'px_base': 'tp1_base', 'px_A': 'tp1_A', 'px_B': 'tp1_B', 'px_C': 'tp1_C'}
base_t = tp['tp1_base']['steady_tok_s_median']
rows = {}
for r, v in px.items():
    val = {int(k): x for k, x in v['val'].items()}
    s = (val[1600]['mean'] - val[1200]['mean']) / math.log(1600 / 1200)
    ratio = tp[full[r]]['steady_tok_s_median'] / base_t if r in full else None
    end = max(val)
    rows[r] = dict(active=v['report']['active_with_head'], bpb_1000=val[1000]['mean'], bpb_end=val[end]['mean'], end_step=end,
                   per_domain_end=val[end], slope_per_ln_tokens=s, full_tok_s_ratio=ratio,
                   equal_time_bpb_end_est=val[end]['mean'] + s * math.log(ratio) if ratio else None,
                   train_loss_last100=v['train_loss_last100'], gnorm=v['gnorm_last'], cv=v['cv_mean_last'], dead=v['dead_last'],
                   mon_last=v['mon_last'])
b = rows['px_base']
for r, x in rows.items():
    x['d_bpb_end_vs_base'] = x['bpb_end'] - b['bpb_end']
    x['d_bpb_1000_vs_base'] = x['bpb_1000'] - b['bpb_1000']
    if x['equal_time_bpb_end_est'] is not None:
        x['d_equal_time_vs_base_est'] = x['equal_time_bpb_end_est'] - b['bpb_end']
print(json.dumps(rows, indent=1))
