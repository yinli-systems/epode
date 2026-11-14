import glob, hashlib, json, os, re
t = open('/opt/keyframe-v12-20261106/mix7b65_v7.env').read()
doms = sorted({x.split('=')[0] for k in ('KF_MIX', 'KF_DECAY_MIX') for x in re.search(k + r'="([^"]+)"', t).group(1).split(',')})
doms += ['fwedu4b_28', 'pg19_28']
out = {}
for d in doms:
    p = os.path.realpath(f'/opt/data17/reels65/{d}')
    if d in ('fwedu4b_28', 'pg19_28'):
        p = sorted(glob.glob(f'/opt/data27/out/w*/{d}'))[0]
    fs = sorted(glob.glob(f'{p}/*.u16'))
    if not fs: out[d] = None; continue
    h = hashlib.md5()
    with open(fs[0], 'rb') as f: h.update(f.read(1 << 24))
    with open(fs[-1], 'rb') as f: f.seek(max(0, os.path.getsize(fs[-1]) - (1 << 24))); h.update(f.read())
    out[d] = [len(fs), sum(os.path.getsize(x) for x in fs), h.hexdigest()[:12]]
print(json.dumps(out))
