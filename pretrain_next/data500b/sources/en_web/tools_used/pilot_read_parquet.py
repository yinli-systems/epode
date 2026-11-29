import sys, os, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc, numpy as np
pa.set_cpu_count(4)
HEAD=int(os.environ.get("HEAD",1500)); TAIL=int(os.environ.get("TAIL",400))
path,col,lo,hi,n,off,seed=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7])
f=pq.ParquetFile(path); names=f.schema_arrow.names
rng=np.random.RandomState(seed); order=rng.permutation(f.num_row_groups); out=[]
per=max(1,(n+off)//min(f.num_row_groups,20)+1)
for g in order:
    t=f.read_row_group(int(g))
    m=pc.and_(pc.greater_equal(t[col],lo),pc.less(t[col],hi))
    if "token_count" in names: m=pc.and_(m,pc.and_(pc.greater_equal(t["language_score"],0.9),pc.and_(pc.greater_equal(t["token_count"],150),pc.less_equal(t["token_count"],100000))))
    idx=np.flatnonzero(m.to_numpy(zero_copy_only=False)); rng.shuffle(idx)
    for i in idx[:per]: out.append(t.slice(int(i),1).to_pylist()[0])
    if len(out)>=n+off: break
for i,r in enumerate(out[off:off+n]):
    x=r["text"]; s=x[:HEAD]+("\n[...]\n"+x[-TAIL:] if len(x)>HEAD+TAIL else x[HEAD:])
    print(f"===== #{off+i} {col}={r[col]:.3f} len={len(x)} url={r.get('url')} dump={r.get('dump')}\n{s}\n")
