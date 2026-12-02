import glob, os, json, time, collections
now = time.time()
for src in ['nemotron_cc_v1_hq', 'nemotron_cc_v2_hq', 'fineweb_edu_s4_old', 'dclm_hq']:
    norm = glob.glob(f'/opt/fd1t/norm/en_web/{src}/*.zst')
    done = glob.glob(f'/opt/fd1t/clean/en_web/{src}/*.fdone')
    recent = [f for f in done if now - os.path.getmtime(f) < 3 * 3600]
    print(f'{src:22s} norm_left={len(norm):5d} filtered={len(done):5d} filtered_last3h={len(recent):4d}')
for c in sorted(glob.glob('/opt/fd1t/reels_s1/nemohq_c*/CHUNK.json')) + sorted(glob.glob('/opt/fd1t/reels_s1/fwedu4_c*/CHUNK.json')):
    j = json.load(open(c)); print(os.path.basename(os.path.dirname(c)), j.get('built_utc'), round(j['stats']['tokens'] / 1e9, 2), json.dumps({k: round(v / 1e9, 2) for k, v in j.get('tokens_by_source', {}).items()}))
