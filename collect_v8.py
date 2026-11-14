#!/usr/bin/env python3
"""Read-only inputs for mix_v8.py from this pod: tokens per domain of the v7 mix (reels65 links), of the v8 repairs
(/opt/data28/out/<base>_v8) and of the new sets (/opt/data27/out/w<W>/<name> for NEW names); the trainer's per-domain
epoch counters twice: the last row before step 26,000 (mix v6 names) and the latest row (mix v7 names).
usage: python3 collect_v8.py <W: 0 on pod N, 1 on pod M> [new set names ...] > collect8_w<W>.json"""
import glob, json, os, re, sys
R = '/opt/keyframe-v12-20261106'; W = sys.argv[1]; NEWN = sys.argv[2:]
toks = lambda d: sum(os.path.getsize(f) for f in glob.glob(f'{d}/*.u16')) // 2 if os.path.isdir(d) else None
txt = open(f'{R}/mix7b65_v7.env').read()
doms = sorted({x.split('=')[0] for k in ('KF_MIX', 'KF_DECAY_MIX') for x in re.search(k + r'="([^"]+)"', txt).group(1).split(',')})
v7 = {d: toks(os.path.realpath(f'/opt/data17/reels65/{d}')) for d in doms}
v6txt = open(f'{R}/mix7b65_v6.env').read()
v6doms = sorted({x.split('=')[0] for k in ('KF_MIX', 'KF_DECAY_MIX') for x in re.search(k + r'="([^"]+)"', v6txt).group(1).split(',')})
v6 = {d: toks(os.path.realpath(f'/opt/data17/reels65/{d}')) for d in v6doms}
v8 = {os.path.basename(p)[:-3]: toks(p) for p in glob.glob('/opt/data28/out/*_v8')}
new = {n: toks(f'/opt/data27/out/w{W}/{n}') for n in NEWN}
before, latest = (None, None), (None, None)
for l in open(f'{R}/runs7b/main/log.jsonl'):
    if '"epochs"' not in l: continue
    try: d = json.loads(l)
    except Exception: continue
    s = d.get('step') or 0
    if s <= 26000: before = (s, d['epochs'])
    latest = (s, d['epochs'])
print(json.dumps(dict(worker=W, v6_tokens=v6, v7_tokens=v7, v8_tokens=v8, new_tokens=new,
                      epochs_v6_step=before[0], epochs_v6=before[1], epochs_v7_step=latest[0], epochs_v7=latest[1])))
