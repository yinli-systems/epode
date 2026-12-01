"""audit_sample.py DIR N [SEED] [FILTER] - print N random records (both slices) for reading; FILTER = substring of meta.item_src/task"""
import glob, io, json, random, sys
import zstandard as zstd
d, n = sys.argv[1], int(sys.argv[2]); rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1); flt = sys.argv[4] if len(sys.argv) > 4 else ""
recs = []
for f in sorted(glob.glob(f"{d}/*/*.jsonl.zst")) + sorted(glob.glob(f"{d}/*/part-*.jsonl.zst")):
    for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
        if rng.random() < 0.02:
            r = json.loads(l)
            if flt in r["meta"]["item_src"] + r["meta"]["task"]: recs.append(r)
for r in rng.sample(recs, min(n, len(recs))):
    m = r["meta"]
    print(f"######## {m['slice']} | {r['lang']} | {m['task']} | {m['item_src']} | fam={m['fam_key']} budget={m.get('budget')} var={m['variant']} pos={m.get('pos')} turns={m['turns']} tok={m['n_tok']}")
    print(r["text"][:2500])
