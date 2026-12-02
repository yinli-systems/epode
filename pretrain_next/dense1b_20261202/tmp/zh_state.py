import glob, os, json
R = '/opt/fd1t'
for s in ['fwedu_zh_v21_45', 'wiki_zh', 'finepdfs_zh', 'cci3_hq', 'cci4_zh_high']:
    n = len(glob.glob(f'{R}/norm/zh/{s}/*.zst')); sh = len(glob.glob(f'{R}/norm/zh/{s}/*.shipped'))
    fd = len(glob.glob(f'{R}/clean/zh/{s}/*.fdone')); cz = len(glob.glob(f'{R}/clean/zh/{s}/*.zst'))
    cd = len(glob.glob(f'{R}/decon/text/zh/{s}/*.cdone')); sg = len(glob.glob(f'{R}/dedup/sig/zh__{s}__*'))
    used = sum(1 for l in open(f'{R}/reels_s1/_used/zh.txt') if f'/{s}/' in l) if os.path.exists(f'{R}/reels_s1/_used/zh.txt') else -1
    st = sorted(glob.glob(f'{R}/clean/zh/{s}/*.stats.json'))[:200]
    kd = [json.load(open(x)) for x in st]
    keep = (sum(k.get('docs_out', k.get('kept', 0)) for k in kd), sum(k.get('docs_in', k.get('docs', 0)) for k in kd)) if kd else None
    print(f'{s:16s} norm_left={n:5d} shipped={sh:5d} clean_fdone={fd:5d} clean_zst={cz:5d} decon_cdone={cd:5d} sig={sg:5d} packed={used:5d} keep(sample)={keep}')
x = sorted(glob.glob(f'{R}/clean/zh/fwedu_zh_v21_45/*.stats.json'))
if x: print(open(x[0]).read()[:600])
