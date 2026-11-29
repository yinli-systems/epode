import json, glob, collections
tot = collections.defaultdict(lambda: [0, 0])
for f in glob.glob("/opt/pretrain_next/data500b/work/math/webstats_*.json"):
    for d, (n, c) in json.load(open(f)).items():
        tot[d][0] += n; tot[d][1] += c
N = sum(v[0] for v in tot.values()); C = sum(v[1] for v in tot.values())
print("docs", N, "chars", C, "domains", len(tot))
top = sorted(tot.items(), key=lambda kv: -kv[1][1])[:45]
for d, (n, c) in top: print("%-35s docs=%7d chars=%5.2f%% avg=%d" % (d, n, 100*c/C, c//n))
for th in (1, 3, 10, 30, 100, 300):
    s = [v for v in tot.values() if v[0] >= th]
    print("domains with >=%d docs: %d domains, %.1f%% docs, %.1f%% chars" % (th, len(s), 100*sum(v[0] for v in s)/N, 100*sum(v[1] for v in s)/C))
