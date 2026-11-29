#!/usr/bin/env python3
"""Paired no-regression gate on validation-suite results (score_valsuite.py outputs).

usage: gate_valsuite.py NEW.json REF.json [REF2.json ...]   (NEW.items.json.gz / REF.items.json.gz must sit beside them)
For every vs_* metric present in NEW and a reference: the reference value is the best among the references (as nonreg.py
does). The tolerance is max(floor, 2 x paired standard error), where the paired SE comes from a bootstrap over the items both
runs scored (same suite => same items in the same order). A metric regresses when it is worse than the reference by more than
the tolerance. Prints 'VSGATE OK n' or 'VSGATE REGRESS n: ...' and exits 0 / 1, like nonreg.py.

Directions and floors are the single source of truth for nonreg_next_vs.py (imported there).
"""
import gzip, json, re, sys
import numpy as np

# (regex, higher_is_better, floor). First match wins. Floors: bpb 0.003 = nonreg_next's bpb_* rule; accuracies are fractions.
RULES = [
    (r'^vs_bpb_', False, 0.003), (r'_bpb(_|$)', False, 0.003), (r'^vs_math_result_nll', False, 0.01), (r'^vs_pos_nll_', False, 0.005),
    (r'^vs_pos_gain$', True, 0.005),
    (r'^vs_code_stub_logp$', False, 0.10), (r'^vs_code_stub_pref$', False, 0.01),
    (r'^vs_eot_mid_logp$', False, 0.10), (r'^vs_end_step1_logp$', False, 0.10),
    (r'^vs_eot_(end_logp|gap)$', True, 0.10), (r'^vs_end_(ans_logp|gap)$', True, 0.10), (r'_auc$', True, 0.01),
    (r'^vs_rep_pref_', False, 0.01), (r'^vs_rep_adv', False, 0.005),
    (r'_margin$', True, 0.05), (r'(_acc|_acc_norm|_em)(_|$)', True, 0.01),
]


def rule(k):
    for rx, hb, fl in RULES:
        if re.search(rx, k):
            return hb, fl
    return True, 0.01


def _val(items):
    """items: list of floats (mean) or [num, den] pairs (ratio)."""
    a = np.asarray(items, float)
    return (a[:, 0].sum() / a[:, 1].sum()) if a.ndim == 2 else a.mean()


def paired_se(a, b, n=400):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b) or len(a) < 2:
        return float('nan')
    r = np.random.default_rng(0); idx = r.integers(0, len(a), (n, len(a)))
    if a.ndim == 2:
        d = a[idx, 0].sum(1) / a[idx, 1].sum(1) - b[idx, 0].sum(1) / b[idx, 1].sum(1)
    else:
        d = a[idx].mean(1) - b[idx].mean(1)
    return float(d.std())


def load(p):
    r = json.load(open(p)); its = {}
    try:
        with gzip.open(p.replace('.json', '') + '.items.json.gz', 'rt') as f:
            its = json.load(f)
    except OSError:
        pass
    return r['metrics'], its


def main():
    new, new_it = load(sys.argv[1]); refs = [load(p) for p in sys.argv[2:]]
    bad, checked = [], 0
    for k, v in sorted(new.items()):
        cand = [(m[k], it.get(k)) for m, it in refs if k in m]
        if not cand:
            continue
        hb, fl = rule(k); checked += 1
        rv, rit = (max if hb else min)(cand, key=lambda t: t[0])
        se = paired_se(new_it.get(k, []), rit) if (rit and k in new_it) else float('nan')
        tol = max(fl, 2 * se) if se == se else fl
        worse = (rv - v) if hb else (v - rv)
        if worse > tol:
            bad.append(f'{k}({v:.4f} vs {rv:.4f}, tol {tol:.4f})'); print('REGRESS', k, round(v, 4), 'ref', round(rv, 4), 'tol', round(tol, 4))
    print(f'VSGATE OK {checked}' if not bad else f'VSGATE REGRESS {len(bad)}: ' + ' '.join(bad))
    sys.exit(0 if not bad else 1)


if __name__ == '__main__':
    main()
