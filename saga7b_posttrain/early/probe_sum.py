"""Per-task summary of a distill_gen2_en.py probe (2026-11-26): kept / asked, mean response length, mean 4-gram repetition,
share of loop-like samples and of natural endings (quality gates of distill_gen_en.py re-applied to what was kept).
usage: probe_sum.py OUT.jsonl MIX TAG"""
import json, re, sys
from collections import Counter, defaultdict
sys.argv, (f, mix, tag) = [sys.argv[0], 'en_textbook', '/dev/null', '0', '0'], sys.argv[1:4]
src = open('/opt/saga_loop/distill/distill_gen_en.py').read().split('\nIT = items()')[0]
dg = {'__name__': 'dg'}; exec(compile(src, 'distill_gen_en.py', 'exec'), dg)
ask = {t: int(n) for t, n in (p.split(':') for p in mix.split(','))}
k = Counter(); ch = defaultdict(int); rep = defaultdict(float); lp = Counter(); end = Counter()
for l in open(f):
    r = json.loads(l); t, x = r['task'], r['response']; k[t] += 1; ch[t] += len(x); rep[t] += dg['rep_frac'](x)
    lp[t] += bool(dg['loop_reason'](x)); end[t] += bool(dg['ENDOK'].search(x))
out = {t: dict(kept=f'{k[t]}/{n}', pct=round(100 * k[t] / n), chars=round(ch[t] / max(1, k[t])), rep4=round(rep[t] / max(1, k[t]), 3),
               loop_pct=round(100 * lp[t] / max(1, k[t]), 1), natural_end_pct=round(100 * end[t] / max(1, k[t]), 1)) for t, n in ask.items()}
print('PROBESUM', tag, json.dumps(out), flush=True)
