import json, glob, random, io, sys, zstandard as zstd
random.seed(20261202)
def sample(pat, k):
    fs = [f for f in glob.glob(pat) if not f.endswith(('.fdone', '.json'))]; out = []
    for f in random.sample(fs, min(4, len(fs))):
        lines = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, 'rb')), encoding='utf-8').readlines()
        out += random.sample(lines, min(k // 4 + 1, len(lines)))
    return [json.loads(l) for l in out[:k]]
def keep_rate(statpat):
    s = [json.load(open(x)) for x in glob.glob(statpat)]
    return (sum(x['docs_out'] for x in s), sum(x['docs_in'] for x in s)) if s else None
for name, pat, st in [('finepdfs_edu_en_top', '/opt/fd1t/clean/en_ref/finepdfs_edu_en_top/part-*.jsonl.zst', '/opt/fd1t/clean/en_ref/finepdfs_edu_en_top/*.stats.json'),
                      ('fwedu_zh_v21_45', '/opt/fd1t/clean/zh/fwedu_zh_v21_45/part-*.jsonl.zst', '/opt/fd1t/clean/zh/fwedu_zh_v21_45/*.stats.json')]:
    kr = keep_rate(st); print(f'\n######## {name}  filter kept {kr[0]}/{kr[1]} docs ({100*kr[0]/kr[1]:.1f}%)' if kr else name)
    for d in sample(pat, 14):
        t = d['text']; print(f'--- chars={len(t)} :: ' + t[:420].replace('\n', ' / '))
