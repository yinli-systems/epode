import glob, io, json, sys, collections, zstandard as zstd
d=sys.argv[1]; files=sorted(glob.glob(d+"/part-*.jsonl.zst"))
cnt=collections.Counter(); byt=collections.Counter(); sc=collections.defaultdict(float); n=0; tb=0
for fn in files:
    with open(fn,"rb") as fh:
        for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh),encoding="utf-8"):
            r=json.loads(l); dm=r["meta"]["domain"]; b=len(r["text"].encode()); cnt[dm]+=1; byt[dm]+=b; n+=1; tb+=b
print("files",len(files),"docs",n,"bytes",tb,"domains",len(cnt))
for dm,b in byt.most_common(45): print(f"{dm:35s} {b/tb*100:5.2f}% bytes  {cnt[dm]:6d} docs")
