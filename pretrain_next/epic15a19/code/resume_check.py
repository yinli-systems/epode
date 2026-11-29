#!/usr/bin/env python3
"""epic15a19: resume equivalence. Continuous run log A (steps 1..220) vs resumed run log B (resumed from step-200 checkpoint).
Per step 201..220: data_sha256 equal, loss_full abs diff, gnorm_full rel diff; also the 'tok_s' and val at 250+ of B.
Thresholds (inherited from the owner-stack admission policy): loss abs <= 1e-3, gnorm rel <= 2%, identical data hashes.
usage: resume_check.py A.log B.log"""
import json, sys
def aud(p):
    d = {}
    for l in open(p):
        if l.startswith('{') and '"step_audit"' in l:
            e = json.loads(l); d[e['step']] = e
    return d
a, b = aud(sys.argv[1]), aud(sys.argv[2])
common = sorted(set(a) & set(b))
rows = [dict(step=s, same_data=a[s]['data_sha256'] == b[s]['data_sha256'], loss_a=a[s]['loss_full'], loss_b=b[s]['loss_full'],
             loss_abs=abs(a[s]['loss_full'] - b[s]['loss_full']), gnorm_a=a[s]['gnorm_full'], gnorm_b=b[s]['gnorm_full'],
             gnorm_rel=abs(a[s]['gnorm_full'] - b[s]['gnorm_full']) / max(a[s]['gnorm_full'], 1e-12),
             skipped=(a[s]['skipped'], b[s]['skipped'])) for s in common]
out = dict(steps=common, rows=rows, all_same_data=all(r['same_data'] for r in rows),
           max_loss_abs=max(r['loss_abs'] for r in rows) if rows else None, max_gnorm_rel=max(r['gnorm_rel'] for r in rows) if rows else None,
           bitwise_loss=all(r['loss_abs'] == 0 for r in rows) if rows else None)
out['passed'] = bool(rows) and out['all_same_data'] and out['max_loss_abs'] <= 1e-3 and out['max_gnorm_rel'] <= 0.02
print(json.dumps(out, indent=1))
