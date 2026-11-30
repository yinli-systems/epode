#!/usr/bin/env python3
"""Per-step divergence of two runs (same data): first step where loss_full / gnorm_full differ bitwise, and the
steps with the largest relative gnorm difference (with the gnorm level, to spot low-gnorm spikes).
usage: divergence.py RUN_A RUN_B"""
import json, sys
def ld(r):
    d = {}
    for l in open(r + '/log.jsonl'):
        if '"step_audit"' in l:
            e = json.loads(l); d[e['step']] = e
    return d
a, b = ld(sys.argv[1]), ld(sys.argv[2]); S = sorted(set(a) & set(b))
first = next((s for s in S if a[s]['loss_full'] != b[s]['loss_full'] or a[s]['gnorm_full'] != b[s]['gnorm_full']), None)
rows = [(s, abs(a[s]['loss_full'] - b[s]['loss_full']), abs(a[s]['gnorm_full'] - b[s]['gnorm_full']) / a[s]['gnorm_full'], a[s]['gnorm_full']) for s in S]
top = sorted(rows, key=lambda r: -r[2])[:6]
print(json.dumps(dict(first_bitwise_diff_step=first, n=len(S),
    top_gnorm_rel=[dict(step=s, loss_abs=round(la, 6), gnorm_rel=round(g, 4), gnorm=round(gn, 4)) for s, la, g, gn in top],
    gnorm_rel_by_decade={f'{lo}-{lo+9}': round(max(r[2] for r in rows if lo <= r[0] <= lo + 9), 4) for lo in range(1, 121, 10) if any(lo <= r[0] <= lo + 9 for r in rows)})))
