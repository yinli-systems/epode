import sys, glob, io, json, zstandard as zstd, collections
d=sys.argv[1]; want=sys.argv[2].split(","); per=int(sys.argv[3]); H=int(sys.argv[4])
files=sorted(glob.glob(d+"/part-*.jsonl.zst"))[:15]
got=collections.defaultdict(list)
for fn in files:
    with open(fn,"rb") as fh:
        for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh),encoding="utf-8"):
            if '"domain": "' not in l: pass
            r=json.loads(l); dm=r["meta"]["domain"]
            if dm in want and len(got[dm])<per: got[dm].append(r)
    if all(len(got[w])>=per for w in want): break
for dm in want:
    for r in got[dm]:
        x=r["text"]; print(f"===== {dm} score={r['meta']['score']} len={len(x)} url={r['url']}\n{x[:H]}\n[...]\n{x[-200:]}\n")
