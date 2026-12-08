"""parquet (Nemotron-CC-Math-v1 4plus / MegaMath web-pro) -> normlib shards under data1t/norm/math/<src>. Resumable per input file."""
import sys, glob, os
sys.path.insert(0, "/opt/pretrain_next/data500b/pipeline/lib")
from multiprocessing import Pool
import pyarrow.parquet as pq
from normlib import ShardWriter
R = "/opt/pretrain_next/data1t"
SRC = {
 "nemotron_cc_math_4plus": dict(glob=R+"/raw/nemotron_cc_math_v1/4plus/*.parquet", license="NVIDIA Open Data License (Nemotron-CC-Math-v1)", repo="nvidia/Nemotron-CC-Math-v1", sel="4plus subset"),
 "megamath_web_pro": dict(glob=R+"/raw/megamath/megamath-web-pro/*.parquet", license="odc-by (MegaMath)", repo="LLM360/MegaMath", sel="megamath-web-pro"),
}
def job(a):
    src, f = a; c = SRC[src]; out = f"{R}/norm/math/{src}"; tag = os.path.basename(f)[:-8]
    if ShardWriter.is_done(out, tag): return
    w = ShardWriter(out, source=src, group="math", license=c["license"], repo=c["repo"], selection=c["sel"], shard_tag=tag)
    pf = pq.ParquetFile(f)
    for b in pf.iter_batches(batch_size=2000):
        for r in b.to_pylist():
            t = r.get("text") or ""
            if len(t) < 200: w.reject(); continue
            meta = {k: r[k] for k in ("math_score", "domain", "finemath_scores") if k in r}
            if isinstance(r.get("metadata"), dict):
                meta.update({k: r["metadata"].get(k) for k in ("finemath_scores", "nemocurator_scores", "category")})
            w.add(text=t, lang="en", orig_id=r.get("id"), url=r.get("url"), meta=meta)
    w.close()
    os.remove(f)  # my own raw download; delete after normalisation
if __name__ == "__main__":
    jobs = [(s, f) for s in SRC for f in sorted(glob.glob(SRC[s]["glob"]))]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 24) as p:
        for i, _ in enumerate(p.imap_unordered(job, jobs)): print("done", i + 1, "/", len(jobs), flush=True)
