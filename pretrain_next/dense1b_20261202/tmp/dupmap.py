import json, collections
R = '/opt/fd1t/reels_s1'
for c in ["code_c000", "code_c001", "code_c002", "code_src_c000", "code_src_c001"]:
    d = json.load(open(f"{R}/{c}/CHUNK.json")); print(c, d["tokens_by_source"], json.dumps(d["cuts"])[:300])
a = [l.strip() for l in open(f"{R}/_used/code.txt")]; b = [l.strip() for l in open(f"{R}/_used/code_src.txt")]
both = sorted(set(a) & set(b)); print('both', len(both), [x.split('/')[-1] for x in both])
print('idx_code', [a.index(x) for x in both], 'idx_src', [b.index(x) for x in both], len(a), len(b))
print(collections.Counter(x.split("/")[-2] for x in a)); print(collections.Counter(x.split("/")[-2] for x in b))
