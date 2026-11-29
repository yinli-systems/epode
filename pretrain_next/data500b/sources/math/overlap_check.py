"""Evidence that AutoMathText arxiv == RedPajama arXiv subset of proof-pile-2 arxiv (same text) and AutoMathText web == OpenWebMath subset (same text).
Samples 3 proof-pile-2 arxiv shards and 1 OpenWebMath shard and compares by arxiv_id / url with my norm shards."""
import io, json, glob, hashlib, sys
import zstandard as zstd, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from normlib import read_shard
RAW = "/opt/pretrain_next/data500b/raw/math/overlap"
def sha(t): return hashlib.sha1(t.encode()).hexdigest()
amt = {}
for f in sorted(glob.glob("/opt/pretrain_next/data500b/norm/math/amt_arxiv/part-0.70-0.80_0.7[0-3]*.zst")):
    for r in read_shard(f): amt[r["meta"]["arxiv_id"]] = sha(r["text"])
print("AMT arxiv ids loaded", len(amt), flush=True)
tot = same = inboth = 0
for k in range(3):
    p = hf_hub_download("EleutherAI/proof-pile-2", f"arxiv/train/arXiv_00{k}.jsonl.zst", repo_type="dataset", local_dir=RAW)
    rd = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8")
    for l in rd:
        r = json.loads(l); m = r["meta"]; m = json.loads(m) if isinstance(m, str) else m; tot += 1
        aid = m.get("arxiv_id") or m.get("id")
        if aid in amt: inboth += 1; same += (sha(r["text"]) == amt[aid])
    print("PP2 arXiv_00%d docs so far" % k, tot, "in AMT(0.70-0.74 shards)", inboth, "identical text", same, flush=True)
# OWM vs AMT web
w = {}
for f in sorted(glob.glob("/opt/pretrain_next/data500b/norm/math/amt_web/part-*.zst")):
    for r in read_shard(f): w[r["url"]] = sha(r["text"])
p = hf_hub_download("open-web-math/open-web-math", "data/train-00000-of-00114-5a023365406cb9c4.parquet", repo_type="dataset", local_dir=RAW)
n = hit = same2 = 0
for b in pq.ParquetFile(p).iter_batches(batch_size=2000, columns=["url", "text"]):
    for r in b.to_pylist():
        n += 1
        if r["url"] in w: hit += 1; same2 += (sha(r["text"]) == w[r["url"]])
print("OWM shard0 docs", n, "urls found in my amt_web", hit, "identical text", same2, "(amt_web total docs %d)" % len(w), flush=True)
