import json, glob, collections
tot = collections.defaultdict(lambda: [0, 0])
for f in glob.glob("/opt/pretrain_next/data500b/work/math/webstats_*.json"):
    for d, (n, c) in json.load(open(f)).items():
        tot[d][0] += n; tot[d][1] += c
s = sorted([(d, v) for d, v in tot.items() if v[0] >= 100], key=lambda kv: -kv[1][1])
print(" ".join("%s:%d" % (d, v[0]) for d, v in s[45:]))
