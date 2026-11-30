"""summarize a run_full log: tok/s median over steps LO..HI, peak GiB, loss/gnorm, skipped steps. usage: summarize_rb.py LOG [LO HI]"""
import json, sys, statistics as st
log = sys.argv[1]; lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (40, 120)
rows, skipped, audits = [], 0, []
for l in open(log):
    if not l.startswith('{'): continue
    try: d = json.loads(l)
    except Exception: continue
    if d.get('event') == 'step_skipped': skipped += 1
    if d.get('event') == 'step_audit': audits.append(d)
    if 'tok_s' in d and 'event' not in d: rows.append(d)
win = [r['tok_s'] for r in rows if lo < r['step'] <= hi]
out = dict(log=log, steps_logged=[r['step'] for r in rows], tok_s_window=f'{lo}-{hi}', tok_s_median=st.median(win) if win else None,
           tok_s_all=[r['tok_s'] for r in rows], peak_gib=max([r['peak_gib'] for r in rows], default=None),
           loss=[r['loss'] for r in rows], gnorm=[r['gnorm'] for r in rows], router_cv_last=rows[-1]['router_cv'] if rows else None,
           skipped=skipped + sum(1 for a in audits if a.get('skipped')), alloc_retries=max([r.get('alloc_retries', 0) for r in rows], default=None))
print(json.dumps(out, indent=1))
