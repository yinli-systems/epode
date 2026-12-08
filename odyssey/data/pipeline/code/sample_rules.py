"""sample_rules.py ROOT OUT N : up to N random docs per rules_v2 reason from decon/text shards (all sources), for precision audits."""
import sys, glob, json, io, os, random, collections, zstandard as zstd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from rules_v2 import rule_reason
R, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); rng = random.Random(5); res = collections.defaultdict(list); seen = collections.Counter(); tot = collections.Counter()
fs = sorted(glob.glob(f"{R}/decon/text/*/*/part-*.jsonl.zst")); rng.shuffle(fs)
for f in fs[:30]:
    g, s = f.split("/")[-3:-1]
    for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
        r = json.loads(l); why = rule_reason(r["text"], g, s); tot[s] += 1
        if not why: continue
        seen[why] += 1; t = r["text"]; row = dict(id=r["id"], src=s, rule=why, n_chars=len(t), head=t if len(t) <= 1900 else t[:1500], tail=t[-400:] if len(t) > 1900 else "")
        if len(res[why]) < n: res[why].append(row)
        elif rng.random() < n / seen[why]: res[why][rng.randrange(n)] = row
with open(out, "w") as fo:
    for k, v in res.items():
        for row in v: fo.write(json.dumps(row, ensure_ascii=False) + "\n")
print("docs scanned", dict(tot)); print("hits", dict(seen))
