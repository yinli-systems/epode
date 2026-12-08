#!/usr/bin/env python3
"""Read-only inputs for mix_v7.py from this pod: tokens per domain (old reels65 dirs, repaired /opt/data26/out/*_v7 dirs,
new /opt/data27/out/w<W>/* sets) and the trainer's latest per-domain epoch counters (runs7b/main/log.jsonl).
usage: python3 collect_v7.py <W: 0 on pod N, 1 on pod M> > collect_w<W>.json"""
import glob, json, os, re, sys
R = '/opt/keyframe-v12-20261106'; W = sys.argv[1]
txt = open(f'{R}/mix7b65_v6.env').read()
doms = sorted({x.split('=')[0] for k in ('KF_MIX', 'KF_DECAY_MIX') for x in re.search(k + r'="([^"]+)"', txt).group(1).split(',')})
def toks(d):
    return sum(os.path.getsize(f) for f in glob.glob(f'{d}/*.u16')) // 2 if os.path.isdir(d) else None
old = {d: toks(os.path.realpath(f'/opt/data17/reels65/{d}')) for d in doms}
new = {os.path.basename(p)[:-3]: toks(p) for p in glob.glob('/opt/data26/out/*_v7')}
new27 = {os.path.basename(p): toks(p) for p in glob.glob(f'/opt/data27/out/w{W}/*') if os.path.isdir(p)}
ep, step = None, None
for l in open(f'{R}/runs7b/main/log.jsonl'):
    if '"epochs"' in l:
        try: d = json.loads(l); ep, step = d['epochs'], d.get('step')
        except Exception: pass
print(json.dumps(dict(worker=W, epochs_step=step, epochs=ep, old_tokens=old, new_tokens=new, new27=new27)))
