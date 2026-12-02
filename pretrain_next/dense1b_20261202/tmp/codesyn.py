import glob, os, time, json
now = time.time()
for src in ['nemo_code_concepts', 'swallow_code_v2', 'opc_anneal_algo', 'opc_anneal_qa', 'opc_anneal_snippet', 'nemotron_code_v3_full', 'spec_scicode']:
    norm = len(glob.glob(f'/opt/fd1t/norm/code/{src}/*.zst')); st4 = len(glob.glob(f'/opt/fd1t/stage4/code/{src}/*'))
    fd = [os.path.getmtime(f) for f in glob.glob(f'/opt/fd1t/clean/code/{src}/*.fdone')]
    last = max(fd) if fd else 0
    print(f'{src:22s} norm_left={norm:4d} in_stage4={st4:3d} filtered={len(fd):4d} last_filtered={time.strftime("%m-%d %H:%M", time.gmtime(last)) if last else "-"}')
cuts = json.load(open('/opt/fd1t/reels_s1/code_syn_c001/CHUNK.json'))['cuts']
print({k: v.get('domain') for k, v in cuts.items()})
