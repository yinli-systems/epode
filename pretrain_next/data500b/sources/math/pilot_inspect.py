import sys, json, io, random, statistics, collections
import zstandard as zstd, pyarrow.parquet as pq
def rows(p, limit=None):
    if p.endswith(".parquet"):
        pf = pq.ParquetFile(p); n=0
        for b in pf.iter_batches(batch_size=2000):
            for r in b.to_pylist():
                yield r; n+=1
                if limit and n>=limit: return
    else:
        fh = open(p,"rb")
        rd = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh),encoding="utf-8") if p.endswith(".zst") else io.TextIOWrapper(fh,encoding="utf-8")
        for i,l in enumerate(rd):
            if limit and i>=limit: return
            yield json.loads(l)
if __name__=="__main__":
    p=sys.argv[1]; limit=int(sys.argv[2]); nshow=int(sys.argv[3]); seed=int(sys.argv[4]) if len(sys.argv)>4 else 0
    R=list(rows(p,limit)); print(len(R),"rows; keys",list(R[0].keys()))
    for k,v in R[0].items():
        if k!="text": print(" ",k,"=",str(v)[:300])
    L=sorted(len(r["text"]) for r in R); print("chars p10/50/90/99",[L[int(len(L)*q)] for q in (.1,.5,.9,.99)], "mean",sum(L)/len(L))
    random.seed(seed)
    for r in random.sample(R,nshow):
        t=r["text"]; meta={k:str(v)[:150] for k,v in r.items() if k!="text"}
        print("\n#########",len(t),meta); print(t[:1500]); 
        if len(t)>1900: print("\n.....[END]....."); print(t[-400:])
