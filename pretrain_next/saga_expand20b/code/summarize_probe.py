#!/usr/bin/env python3
"""Probe table from train_text13_expand log.jsonl files.
usage: summarize_probe.py RUN_DIR [RUN_DIR ...] [--at 10,50,100,...]  -> markdown + JSON on stdout
Per run: loss (mean of the 10-step log rows in a window around the step), grad-norm, router_cv (max over layers), copy_cv,
copy shares, twin cosines (event twin), held-out BPB mean (event val), skipped steps, spikes (loss > 1.1 x running median),
max grad-norm, tok/s and peak memory."""
import json, os, statistics, sys

av = sys.argv[1:]
args = [x for i, x in enumerate(av) if not x.startswith('--') and not (i and av[i - 1] == '--at')]
at = [int(x) for x in (sys.argv[sys.argv.index('--at') + 1].split(',') if '--at' in sys.argv else '1,10,50,100,200,400,600,800,1000,1200,1500,2000'.split(','))]
out = {}
for d in args:
    rows = [json.loads(l) for l in open(os.path.join(d, 'log.jsonl'))]
    tr = [r for r in rows if 'loss' in r and 'event' not in r]
    val = {r['step']: r for r in rows if r.get('event') == 'val'}
    tw = {r['step']: r for r in rows if r.get('event') == 'twin'}
    sk = [r for r in rows if r.get('event') == 'step_skipped']
    losses = [r['loss'] for r in tr]
    spikes = []
    for i, r in enumerate(tr):
        prev = losses[max(0, i - 10):i]
        if len(prev) >= 3 and r['loss'] > 1.1 * statistics.median(prev):
            spikes.append((r['step'], r['loss']))
    last = tr[-1]['step'] if tr else 0
    tab = []
    for s in [x for x in at if x <= last] + ([last] if last not in at else []):
        near = min(tr, key=lambda r: abs(r['step'] - s))
        v = val.get(s) or (val.get(min(val, key=lambda k: abs(k - s))) if val else None)
        t = tw.get(s) or (tw.get(min(tw, key=lambda k: abs(k - s))) if tw else None)
        tab.append(dict(step=near['step'], loss=near['loss'], gnorm=near['gnorm'], router_cv=near.get('router_cv'), cv_mean=near.get('cv_mean'),
                        copy_cv=near.get('copy_cv'), copy_share=near.get('copy_share'), dead=near.get('dead'),
                        twin_step=t and t['step'], cos12_w13=t and t['mean']['cos12_w13'], cos10_w13=t and t['mean']['cos10_w13'],
                        cos12_w2=t and t['mean']['cos12_w2'], router_cos12=t and t['mean']['router_cos12'],
                        val_step=v and v['step'], bpb=v and v['mean']))
    out[os.path.basename(d.rstrip('/'))] = dict(
        table=tab, val={k: v['mean'] for k, v in sorted(val.items())}, val_domains={k: v['bpb'] for k, v in sorted(val.items())},
        layer_rms={k: v.get('layer_rms') for k, v in sorted(val.items())}, skipped=len(sk), spikes=spikes[:20],
        max_gnorm=max((r['gnorm'] for r in tr), default=None), tok_s=statistics.median([r['tok_s'] for r in tr[2:]] or [0]),
        peak_gib=max((r.get('peak_gib', 0) for r in tr), default=None), last_step=last,
        loss_last50=round(statistics.mean([r['loss'] for r in tr if r['step'] > last - 50] or [0]), 4))
for name, o in out.items():
    print(f"\n### {name}  (tok/s {o['tok_s']:.0f}, peak {o['peak_gib']} GiB, skipped {o['skipped']}, max gnorm {o['max_gnorm']}, spikes {len(o['spikes'])})")
    print('| step | loss | gnorm | router_cv | copy_cv | cos12 W13 | cos10 W13 | cos12 W2 | router cos12 | val BPB (step) |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for r in o['table']:
        print(f"| {r['step']} | {r['loss']} | {r['gnorm']} | {r['router_cv']} | {r['copy_cv']} | {r['cos12_w13']} | {r['cos10_w13']} | {r['cos12_w2']} | {r['router_cos12']} | {r['bpb']} ({r['val_step']}) |")
    print('val BPB by step:', json.dumps(o['val']))
print('\nJSON ' + json.dumps(out))
