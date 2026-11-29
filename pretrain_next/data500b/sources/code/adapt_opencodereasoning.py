"""Adapter: nvidia/OpenCodeReasoning split_0 (R1 reasoning traces + solution; input problem text present). STYLE = explained -> kept apart, capped (~3.5 GB of text ~ 1B tokens).
Rules: input not '-' and >= 100 chars; output (<think> trace + answer) <= 20k chars and contains a fenced code block; problem statement fingerprint not in bench set; hash-sample P (default 0.18) per row.
Records: text = problem + '\\n\\n' + output (as published), meta.style='explained', meta.source/difficulty/dataset/split/solution."""
import os, sys, json, re, collections, hashlib
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, HfApi
from normlib import ShardWriter
from fp_util import stmt_fp
FP = json.load(open("/opt/pretrain_next/data500b/work/code/bench_fp.json")); FPS = set(FP["stmt"])
P = float(os.environ.get("P", "0.18")); OUT = "/opt/pretrain_next/data500b/norm/code/qa_opencodereasoning"; RAW = "/opt/pretrain_next/data500b/raw/code/ocr"
def hp(s): return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
for fn in [f for f in HfApi().list_repo_files("nvidia/OpenCodeReasoning", repo_type="dataset") if f.startswith("split_0/")]:
    tag = os.path.basename(fn)[:20]
    if ShardWriter.is_done(OUT, tag): continue
    p = hf_hub_download("nvidia/OpenCodeReasoning", fn, repo_type="dataset", local_dir=RAW)
    w = ShardWriter(OUT, "qa_opencodereasoning", "code", "cc-by-4.0", "nvidia/OpenCodeReasoning", "split_0", "", __doc__.split("Rules:")[1].split("Records")[0].strip(), tag); st = collections.Counter()
    f = pq.ParquetFile(p)
    for i in range(f.metadata.num_row_groups):
        for r in f.read_row_group(i).to_pylist():
            if hp(r["id"]) >= P: st["sample"] += 1; continue
            q, o = r["input"] or "", r["output"] or ""
            if len(q) < 100 or q.strip() == "-": st["no_problem"] += 1; continue
            if len(o) > 20000 or "```" not in o: st["output"] += 1; continue
            if stmt_fp(q) in FPS: st["bench_stmt"] += 1; continue
            w.add(q.strip() + "\n\n" + o.strip() + "\n", "en", orig_id=r["id"], meta=dict(style="explained", kind="problem_reasoning_solution", origin=r["source"], dataset=r["dataset"], split=r["split"], difficulty=r["difficulty"], solution=r["solution"]))
    w.reject(sum(st.values())); w.close(); os.remove(p); print("done", tag, w.stats["docs"], w.stats["bytes"], dict(st), flush=True)
