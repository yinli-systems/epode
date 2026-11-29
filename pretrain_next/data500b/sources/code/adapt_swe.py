"""Adapter: software-engineering issue+patch sets -> norm/code/qa_<source>/ . sources: swe_rebench (nebius, `filtered` split), swe_gym (SWE-Gym/SWE-Gym train), swe_bench_train (princeton-nlp/SWE-bench TRAIN split only).
text = repo + issue + gold patch (diff fence); meta = test_patch, FAIL_TO_PASS, PASS_TO_PASS, base_commit, hints, version, licence, ...
EXCLUDED (counted): instance_id in SWE-bench test/Lite/Verified/dev; repo@base_commit in those; issue-statement fingerprint match; patch > 30k chars; issue < 80 chars.
usage: adapt_swe.py SOURCE"""
import os, sys, json, re, collections, hashlib
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from normlib import ShardWriter
from fp_util import stmt_fp
FP = json.load(open("/opt/pretrain_next/data500b/work/code/bench_fp.json")); FPS, IDS, RC = set(FP["stmt"]), set(FP["swe_ids"]), set(FP["swe_repo_commit"])
RAW = "/opt/pretrain_next/data500b/raw/code/swe"
CFG = {"swe_rebench": ("nebius/SWE-rebench", "data/filtered-00000-of-00001.parquet", "cc-by-4.0 (dataset); per-repo licence in meta.license_name; permissive only"),
       "swe_gym": ("SWE-Gym/SWE-Gym", "data/train-00000-of-00001.parquet", "mit (dataset)"),
       "swe_bench_train": ("princeton-nlp/SWE-bench", "data/train-00000-of-00001.parquet", "see dataset card (underlying repo licences)")}
PERMISSIVE = re.compile(r"mit|apache|bsd|isc|unlicense|cc0|zlib|python software|psf|public domain|zope", re.I)
def run(src):
    repo, fn, lic = CFG[src]; out = f"/opt/pretrain_next/data500b/norm/code/qa_{src}"; tag = "all"
    if ShardWriter.is_done(out, tag): return
    p = hf_hub_download(repo, fn, repo_type="dataset", local_dir=RAW)
    w = ShardWriter(out, "qa_" + src, "code", lic, repo, fn, "", "issue+gold patch; exclusions: SWE-bench test/lite/verified/dev ids, repo@commit, statement fp; permissive licence only (rebench)", tag)
    st = collections.Counter(); f = pq.ParquetFile(p)
    for i in range(f.metadata.num_row_groups):
        for r in f.read_row_group(i).to_pylist():
            iid, ps, patch = r["instance_id"], (r["problem_statement"] or "").strip(), (r["patch"] or "")
            if iid in IDS: st["bench_id"] += 1; continue
            if f'{r["repo"]}@{r["base_commit"]}' in RC: st["bench_repo_commit"] += 1; continue
            if stmt_fp(ps) in FPS: st["bench_stmt"] += 1; continue
            if len(ps) < 80: st["short_issue"] += 1; continue
            if len(patch) > 30000 or len(patch) < 30: st["patch_size"] += 1; continue
            if len(ps) > 15000: ps = ps[:15000].rsplit("\n", 1)[0] + "\n[...]"
            if src == "swe_rebench":
                ln = r.get("license_name")
                if not ln or not PERMISSIVE.search(ln): st["license"] += 1; continue
            if src == "swe_gym" and False: pass
            meta = {k: r.get(k) for k in ("instance_id", "repo", "base_commit", "created_at", "version", "hints_text", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS", "license_name") if k in r}
            if src == "swe_rebench": meta["llm_score"] = (r["meta"] or {}).get("llm_score") if isinstance(r.get("meta"), dict) else None
            meta["kind"] = "issue_patch"
            text = f"Repository: {r['repo']}\n\nIssue:\n\n{ps}\n\nFix (patch):\n\n```diff\n{patch.rstrip()}\n```\n"
            w.add(text, "en", orig_id=iid, meta=meta)
    w.reject(sum(st.values())); w.close(); os.remove(p); print("done", src, w.stats["docs"], dict(st), flush=True)
if __name__ == "__main__": run(sys.argv[1])
