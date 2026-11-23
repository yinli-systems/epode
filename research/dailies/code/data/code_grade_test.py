"""Exercise darkroom v3.2's raw-code path (license -> language -> quality -> ast -> Stack-Edu) on permissive files."""
import os, sys, time, collections, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq
import keyframe_darkroom_v32 as kd
from huggingface_hub import hf_hub_download
kd.worker_init(sys.argv[1])
files = [f for f in sorted(glob.glob(f"{kd.CACHE}/datasets--codeparrot--github-code-clean/snapshots/*/data/*.parquet")) if os.path.exists(f)]
path = files[0] if files else hf_hub_download("codeparrot/github-code-clean", "data/train-00007-of-00880.parquet", repo_type="dataset", cache_dir=kd.CACHE)
t = pq.read_table(path, columns=["code", "language", "license", "size"]).to_pydict()
batch = [("code", c, {"language": l, "license": li, "size": s}) for c, l, li, s in zip(t["code"], t["language"], t["license"], t["size"])
         if (li or "").lower() in kd.PERMISSIVE_CODE][:600]
t0 = time.time(); res = kd.develop(batch); dt = time.time() - t0
by = collections.defaultdict(collections.Counter)
for (_, _, ex), r in zip(batch, res):
    by[ex["language"]][r["reason"] or "KEPT"] += 1
for lang, c in sorted(by.items(), key=lambda kv: -sum(kv[1].values())):
    n = sum(c.values()); print(f"{lang:12s} n={n:4d} kept={c['KEPT']:4d} ({c['KEPT']/n:.0%})  {dict(c.most_common(4))}")
graded = sum(1 for (_, _, ex) in batch if ex["language"] in kd.STACK_EDU)
print(f"{len(batch)} docs in {dt:.0f}s ({dt/max(1,graded):.2f}s per graded file, 1 process); kept tokens {sum(len(r['tok']) for r in res if not r['reason'])}")
