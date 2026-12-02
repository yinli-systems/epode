import glob, os, json, time
a = json.load(open('/opt/fd1t/code/accepted_cuts.json'))
for k in sorted(a):
    if 'industry' in k or k.startswith('_'):
        v = a[k]
        if k.startswith('_'):
            print(k, [x for x in (v if isinstance(v, dict) else {}) if 'industry' in x])
        else:
            print(k, json.dumps(v)[:200])
for src in ['industry2_en_hq', 'industry2_zh_hq', 'txt360_hn', 'ultrafineweb_en_l1hq', 'nemotron_cc_v21_hq', 'nemotron_cc_v2_hq']:
    for g in ['en_web', 'zh', 'en_ref']:
        n = glob.glob(f'/opt/fd1t/norm/{g}/{src}/*.zst'); c = glob.glob(f'/opt/fd1t/clean/{g}/{src}/*.fdone'); s = glob.glob(f'/opt/fd1t/stage4/{g}/{src}/*')
        r = glob.glob(f'/opt/fd1t/raw/{g}/{src}/*') + glob.glob(f'/opt/fd1t/raw/{src}/*')
        if n or c or s or r:
            print(f'{g}/{src:22s} raw={len(r):5d} norm_left={len(n):5d} stage4={len(s):3d} filtered={len(c):5d}')
for m in glob.glob('/opt/fd1t/norm/en_web/industry2_en_hq/MANIFEST.json'):
    t = json.load(open(m)).get('totals', {}); print('industry2_en_hq manifest totals', t)
