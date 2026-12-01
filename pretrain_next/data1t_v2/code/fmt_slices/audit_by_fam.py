"""audit_by_fam.py DIR K [SEED] - print K random records per answer-format family (and multi-turn kinds) for reading"""
import collections, glob, io, json, random, sys
import zstandard as zstd
d, k = sys.argv[1], int(sys.argv[2]); rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 5)
pool = collections.defaultdict(list)
for f in sorted(glob.glob(f"{d}/*/part-*.jsonl.zst")):
    for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
        if rng.random() < 0.05:
            r = json.loads(l); m = r["meta"]
            pool[m["fam_key"]].append(r)
            if m.get("multi"): pool["multi:" + m["multi"]].append(r)
            if m.get("budget") and m["budget"] != "brief": pool["budget:" + m["budget"]].append(r)
for key in sorted(pool):
    for r in rng.sample(pool[key], min(k, len(pool[key]))):
        m = r["meta"]
        print(f"######## [{key}] {m['slice']} | {r['lang']} | {m['task']} | var={m['variant']} turns={m['turns']}")
        print(r["text"][-1400:] if len(r["text"]) > 1400 else r["text"])
