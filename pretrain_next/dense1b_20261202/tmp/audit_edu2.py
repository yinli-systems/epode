import json, glob, random, io, zstandard as zstd
random.seed(7)
def docs(pat, k):
    fs = sorted(glob.glob(pat)); out = []
    for f in random.sample(fs, min(3, len(fs))):
        ls = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, 'rb')), encoding='utf-8').readlines()
        out += [json.loads(l) for l in random.sample(ls, min(k, len(ls)))]
    return out[:k]
for name, pat, k in [('stackexchange', '/opt/fd1t/decon/text/en_ref/stackexchange/part-*.jsonl.zst', 8), ('pressbooks', '/opt/fd1t/decon/text/en_ref/pressbooks/part-*.jsonl.zst', 6),
                     ('openstax', '/opt/fd1t/decon/text/en_ref/openstax/part-*.jsonl.zst', 6), ('oercommons', '/opt/fd1t/decon/text/en_ref/oercommons/part-*.jsonl.zst', 6),
                     ('finepdfs_edu_zh_top', '/opt/fd1t/decon/text/zh/finepdfs_edu_zh_top/part-*.jsonl.zst', 6)]:
    st = [json.load(open(x)) for x in glob.glob(pat.replace('/decon/text/', '/clean/').replace('part-*.jsonl.zst', '*.stats.json'))]
    kept = (sum(x['docs_out'] for x in st), sum(x['docs_in'] for x in st)) if st else (0, 0)
    print(f'\n######## {name}: filter kept {kept[0]}/{kept[1]}')
    for d in docs(pat, k): t = d['text']; print(f'--- chars={len(t)} :: ' + t[:360].replace('\n', ' / '))
