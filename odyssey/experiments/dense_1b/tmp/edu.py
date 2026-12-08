import json, glob, os
a = json.load(open('/opt/fd1t/code/accepted_cuts.json'))
rej = {k: v for k, v in a.items() if k.startswith('_')}
for s in ['finepdfs_edu_en', 'finepdfs_en', 'libretexts', 'pressbooks', 'pubmed_sci', 'gutenberg', 'doab', 'stackexchange', 'cosmopedia_en', 'dolmino_mix', 'arxiv_papers', 'pes2o', 'wiki_en', 'spec_stem', 'spec_wiki', 'spec_rqa', 'nemotron_spec_v1']:
    cut = a.get(s); where = [k for k, v in rej.items() if isinstance(v, dict) and s in v]
    fd = glob.glob(f'/opt/fd1t/clean/en_ref/{s}/*.fdone'); nl = glob.glob(f'/opt/fd1t/norm/en_ref/{s}/*.zst')
    used = sum(1 for f in glob.glob('/opt/fd1t/reels_s1/_used/*.txt') for l in open(f) if f'/{s}/' in l)
    print(f'{s:18s} cut={json.dumps(cut)[:90] if cut else "-":90s} excluded_in={where} filtered={len(fd)} norm_left={len(nl)} packed_shards={used}')
for c in sorted(glob.glob('/opt/fd1t/reels_s1/fwedu4_c*/CHUNK.json'))[:3]:
    j = json.load(open(c)); print(os.path.basename(os.path.dirname(c)), {k: j['stats'][k] for k in ('docs', 'kept', 'dup', 'low', 'rule', 'para_dup')})
