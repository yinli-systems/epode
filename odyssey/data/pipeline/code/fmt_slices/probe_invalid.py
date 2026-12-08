import glob, io, json, collections, zstandard as zstd, fmt_item
c = collections.Counter(); ex = {}
for f in sorted(glob.glob("/opt/fd1t/synth/_work/items/*.jsonl.zst")):
    for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
        it = json.loads(l); r = fmt_item.validate(it)
        if r:
            c[(it["source"], r)] += 1; ex.setdefault((it["source"], r), (it["question"][:200], (it.get("steps") or [""])[:2]))
for k, v in c.most_common(20): print(v, k, ex[k])
