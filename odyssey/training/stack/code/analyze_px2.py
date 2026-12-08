#!/usr/bin/env python3
"""epic15a19: compact table for the C-proxy LR x horizon sweep and ablations (jobs_px2) + px_C (jobs_px1).
Per run: val mean / per-domain at each val step, final train loss (last 100 steps), gnorm (last, max), skips, Tier-0 mon at the
last mon step (last-layer act_rms, max act_maxrms, attn/logit absmax, lambda max, routed share first/last, eff experts first/last,
bias-changed top-k fraction per layer if present, reserved-row norm). usage: analyze_px2.py RUN [RUN...] -> JSON"""
import json, sys
W = '/opt/pretrain_next/epic15a19_20261129'
out = {}
for r in sys.argv[1:]:
    try: ev = [json.loads(l) for l in open(f'{W}/runs/{r}/log.jsonl') if l.startswith('{')]
    except FileNotFoundError: out[r] = None; continue
    val = {e['step']: e for e in ev if e.get('event') == 'val'}
    mon = [e for e in ev if e.get('event') == 'mon']
    tr = [e for e in ev if 'loss' in e and 'step' in e and e.get('event') is None]
    last = tr[-1] if tr else {}
    tail = [e['loss'] for e in tr if e['step'] > last.get('step', 0) - 100]
    m = mon[-1] if mon else {}
    def f(k, fn):
        try: return fn(m[k])
        except Exception: return None
    out[r] = dict(last_step=last.get('step'), lr=None, train_loss_last100=round(sum(tail) / len(tail), 4) if tail else None,
                  gnorm_last=last.get('gnorm'), gnorm_max=max((e.get('gnorm', 0) for e in tr), default=None),
                  skips=sum(1 for e in ev if e.get('event') in ('skip', 'skipped', 'guard_skip')), dead_last=last.get('dead'),
                  val={s: round(v['mean'], 4) for s, v in sorted(val.items())},
                  val_end_domains=val[max(val)]['bpb'] if val else None,
                  mon_step=m.get('step'), act_rms_last=f('act_rms', lambda x: x[-1]), act_maxrms_max=f('act_maxrms', max),
                  attn_logit_max=f('attn_logit_absmax', max), logit_absmax=m.get('logit_absmax'), lam_max=f('lam', max),
                  lam_last2=f('lam', lambda x: x[-2:]), routed_share_first_last=f('moe_routed_share', lambda x: (x[0], x[-1])),
                  eff_experts_first_last=f('moe_eff_experts', lambda x: (x[0], x[-1])),
                  bias_changed_topk=m.get('moe_bias_changed_topk'), gain_absmax=m.get('gain_absmax'),
                  emb=m.get('emb'), w_maxrms_max=f('w_maxrms', lambda x: {k: max(v) for k, v in x.items()}))
    st = next((e for e in ev if e.get('event') == 'start'), {})
    out[r]['lr'] = st.get('args', {}).get('lr'); out[r]['steps'] = st.get('args', {}).get('steps')
print(json.dumps(out, indent=1))
