#!/usr/bin/env python3
"""Read-only inputs for mix_v9.py from this pod: tokens per domain of the v6 / v7 / v8 mixes (their reels65 links), of the
new fix sets (/opt/data30/out/w<W>/<name>), and the trainer's per-domain epoch counters at three points: the last row at
or before step 26,000 (mix v6 names), at or before 27,000 (mix v7 names) and the latest row (mix v8 names). The counters
are cumulative per name across restarts; a name that left the mix stops appearing in later rows.
usage: python3 collect_v9.py <W: 0 on pod N, 1 on pod M> [new set names ...] > collect9_w<W>.json"""
import glob, json, os, re, sys
R = '/opt/keyframe-v12-20261106'; W = sys.argv[1]; NEWN = sys.argv[2:]
toks = lambda d: sum(os.path.getsize(f) for f in glob.glob(f'{d}/*.u16')) // 2 if os.path.isdir(d) else None
def doms(env):
    txt = open(f'{R}/{env}').read()
    return sorted({x.split('=')[0] for k in ('KF_MIX', 'KF_DECAY_MIX') for x in re.search(k + r'="([^"]+)"', txt).group(1).split(',')})
out = dict(worker=W)
for v in ('v6', 'v7', 'v8'):
    out[f'{v}_tokens'] = {d: toks(os.path.realpath(f'/opt/data17/reels65/{d}')) for d in doms(f'mix7b65_{v}.env')}
out['new_tokens'] = {n: toks(f'/opt/data30/out/w{W}/{n}') for n in NEWN}
pts = {'v6': (26000, None), 'v7': (27000, None), 'v8': (10 ** 9, None)}
for l in open(f'{R}/runs7b/main/log.jsonl'):
    if '"epochs"' not in l: continue
    try: d = json.loads(l)
    except Exception: continue
    s = d.get('step') or 0
    for k, (lim, _) in pts.items():
        if s <= lim: pts[k] = (lim, (s, d['epochs']))
for k, (_, row) in pts.items():
    out[f'epochs_{k}_step'], out[f'epochs_{k}'] = (row if row else (None, None))
print(json.dumps(out))
