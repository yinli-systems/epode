#!/usr/bin/env python3
"""epic15a19: proxy comparison. Per run: val BPB per domain at each val step, train loss, last 'mon' Tier-0 metrics.
Equal-token: BPB at the same step. Equal-time projection: for full-size tok/s ratio r (candidate/base), the candidate sees r x tokens
in the same GPU time; we estimate the BPB gain from the base's own stable-phase slope dBPB/dlog(tokens) (steps 600..1600).
usage: analyze_px.py RUN [RUN...]  -> JSON on stdout"""
import json, sys, math, glob, os
W = '/opt/pretrain_next/epic15a19_20261129'
res = {}
for r in sys.argv[1:]:
    ev = [json.loads(l) for l in open(f'{W}/runs/{r}/log.jsonl')]
    val = {e['step']: e for e in ev if e.get('event') == 'val'}
    mon = [e for e in ev if e.get('event') == 'mon']
    tr = [e for e in ev if 'loss' in e and 'step' in e and e.get('event') is None]
    start = next(e for e in ev if e.get('event') == 'start')
    skipped = sum(1 for e in ev if e.get('event') in ('skip', 'skipped', 'guard_skip'))
    last = tr[-1] if tr else {}
    loss_tail = [e['loss'] for e in tr if e['step'] > (last.get('step', 0) - 100)]
    res[r] = dict(params=start.get('params'), report=start.get('report'), last_step=last.get('step'),
                  train_loss_last100=sum(loss_tail) / len(loss_tail) if loss_tail else None,
                  gnorm_last=last.get('gnorm'), gnorm_ema_last=last.get('gnorm_ema'), tok_s_last=last.get('tok_s'),
                  cv_mean_last=last.get('cv_mean'), dead_last=last.get('dead'), skipped_events=skipped,
                  val={s: dict(mean=v['mean'], **v['bpb']) for s, v in sorted(val.items())},
                  mon_last={k: v for k, v in (mon[-1] if mon else {}).items() if k not in ('event',)})
print(json.dumps(res, indent=1))
