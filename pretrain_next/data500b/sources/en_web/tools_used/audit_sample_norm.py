import sys, os, glob, random, json, io, zstandard as zstd
d,n,off,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
HEAD=int(os.environ.get("HEAD",1500)); TAIL=int(os.environ.get("TAIL",400))
files=sorted(glob.glob(d+"/part-"+os.environ.get('DUMPPFX','')+"*.jsonl.zst")); rnd=random.Random(seed); rnd.shuffle(files)
docs=[]
per=max(1,(n+off)//min(len(files),30)+1)
for fn in files:
    with open(fn,"rb") as fh:
        rd=io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh),encoding="utf-8")
        got=[]
        for i,l in enumerate(rd):
            if i>=4000: break
            if rnd.random()<0.03: got.append(l)
            if len(got)>=per: break
    docs+= [r for r in (json.loads(x) for x in got) if os.environ.get('MINSC') is None or float(os.environ['MINSC'])<=r['meta']['score']<float(os.environ.get('MAXSC',99))][:per]
    if len(docs)>=n+off: break
for i,r in enumerate(docs[off:off+n]):
    x=r["text"]; s=x[:HEAD]+("\n[...]\n"+x[-TAIL:] if len(x)>HEAD+TAIL else x[HEAD:])
    print(f"===== #{off+i} id={r['id'][:40]} len={len(x)} meta={ {k:v for k,v in (r.get('meta') or {}).items() if k in ('score','dump','domain','fasttext_score')} } url={r.get('url')}\n{s}\n")
