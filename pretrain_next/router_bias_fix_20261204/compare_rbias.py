#!/usr/bin/env python3
"""compare_rbias.py FLAGSHIP_LOG ARM_LOG [ARM_LOG ...] (2026-12-04, router-bias fix A/B). For each single-B300 arm continued from step 4000
vs the flagship's own steps 4001..: data sha equality per step, loss difference (per step and mean over windows), and router balance of the
first MoE layers (cv per logged step, mean |change| between consecutive logs = oscillation, mean cv) plus the deep-layer mean cv."""
import json, sys
def load(p):
    A, L = {}, {}
    for l in open(p):
        l = l.strip()
        if not l.startswith('{'): continue
        try: d = json.loads(l)
        except Exception: continue
        if d.get('event') == 'step_audit': A[d['step']] = d
        elif 'loss' in d and 'cv_layers' in d and 'event' not in d: L[d['step']] = d
    return A, L
fa, fl = load(sys.argv[1])
def osc(L, i):
    s = sorted(L); v = [L[k]['cv_layers'][i] for k in s]
    return (sum(abs(a - b) for a, b in zip(v[1:], v)) / max(1, len(v) - 1), sum(v) / max(1, len(v)), max(v) if v else 0)
def row(name, A, L, steps):
    s = [k for k in steps if k in A and k in fa]
    same = sum(A[k]['data_sha256'] == fa[k]['data_sha256'] for k in s)
    dl = [A[k]['loss_full'] - fa[k]['loss_full'] for k in s]
    ls = sorted(k for k in L if k in fl)
    out = dict(name=name, steps=f'{s[0]}-{s[-1]}' if s else '-', n=len(s), data_sha_equal=f'{same}/{len(s)}',
               dloss_mean=round(sum(dl) / max(1, len(dl)), 5), dloss_first5=[round(x, 5) for x in dl[:5]],
               dloss_last50_mean=round(sum(dl[-50:]) / max(1, len(dl[-50:])), 5), loss_mean=round(sum(A[k]['loss_full'] for k in s) / max(1, len(s)), 4))
    for i in range(4):
        o = osc({k: L[k] for k in ls}, i); f = osc({k: fl[k] for k in ls}, i)
        out[f'moe{i}'] = dict(osc=round(o[0], 3), cv=round(o[1], 3), max=round(o[2], 3), flagship_osc=round(f[0], 3), flagship_cv=round(f[1], 3), flagship_max=round(f[2], 3))
    deep = lambda LL: sum(sum(LL[k]['cv_layers'][8:]) / len(LL[k]['cv_layers'][8:]) for k in ls) / max(1, len(ls))
    out['deep_cv'] = dict(arm=round(deep(L), 3), flagship=round(deep(fl), 3)) if ls else None
    out['load_max'] = dict(arm=round(sum(L[k]['load_max'] for k in ls) / max(1, len(ls)), 3), flagship=round(sum(fl[k]['load_max'] for k in ls) / max(1, len(ls)), 3)) if ls else None
    return out
for p in sys.argv[2:]:
    A, L = load(p); steps = sorted(A)
    print(json.dumps(row(p.split('/')[-1], A, L, steps), ensure_ascii=False))
