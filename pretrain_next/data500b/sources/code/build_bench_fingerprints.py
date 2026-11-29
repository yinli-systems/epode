"""Build exclusion fingerprints from benchmark TEST splits (used only to DROP matching problems; test content is never ingested).
Output: work/code/bench_fp.json {stmt: [hashes of normalised statement prefixes], cf: [contest/index ids], swe_ids: [...], swe_repo_commit: [...]}
Run: HF_HOME=/opt/hf_home python build_bench_fingerprints.py"""
import json, hashlib, re, os, sys, glob
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, HfApi
sys.path.insert(0, os.path.dirname(__file__))
from fp_util import stmt_fp
OUT = "/opt/pretrain_next/data500b/work/code/bench_fp.json"
T = "/opt/pretrain_next/data500b/work/code/_bench_tmp"; os.makedirs(T, exist_ok=True)
fp, cf, swe_ids, swe_rc, counts = set(), set(), set(), set(), {}
def dl(repo, fn): return hf_hub_download(repo, fn, repo_type="dataset", local_dir=T)
def add(name, texts):
    n = 0
    for t in texts:
        h = stmt_fp(t)
        if h: fp.add(h); n += 1
    counts[name] = n
def iter_pq(path, cols):
    f = pq.ParquetFile(path)
    for i in range(f.metadata.num_row_groups):
        yield from f.read_row_group(i, columns=cols).to_pylist()
api = HfApi()
# code_contests valid + test
fs = api.list_repo_files("deepmind/code_contests", repo_type="dataset")
for fn in fs:
    if fn.startswith("data/test") or fn.startswith("data/valid"):
        rows = list(iter_pq(dl("deepmind/code_contests", fn), ["name", "description", "cf_contest_id", "cf_index"]))
        add("code_contests:" + fn.split("/")[1][:5], (r["description"] for r in rows))
        for r in rows:
            if r["cf_contest_id"]: cf.add(f'{r["cf_contest_id"]}/{r["cf_index"]}')
# TACO test
for fn in api.list_repo_files("BAAI/TACO", repo_type="dataset"):
    if fn.startswith("ALL/test"):
        rows = list(iter_pq(dl("BAAI/TACO", fn), ["question", "url"]))
        add("taco_test", (r["question"] for r in rows))
        for r in rows:
            m = re.search(r"codeforces\.com/(?:problemset/problem|contest)/(\d+)/(?:problem/)?(\w+)", r["url"] or "")
            if m: cf.add(f"{m.group(1)}/{m.group(2)}")
# APPS test
p = dl("codeparrot/apps", "test.jsonl")
qs = []
for l in open(p):
    d = json.loads(l); qs.append(d["question"])
    m = re.search(r"codeforces\.com/(?:problemset/problem|contest)/(\d+)/(?:problem/)?(\w+)", d.get("url") or "")
    if m: cf.add(f"{m.group(1)}/{m.group(2)}")
add("apps_test", qs); os.remove(p)
# open-r1/codeforces test split (recent contests) -> ids + statements
rows = list(iter_pq(dl("open-r1/codeforces", "data/test-00000-of-00001.parquet"), ["id", "contest_id", "index", "title", "description"]))
add("openr1_cf_test", (r["description"] for r in rows))
for r in rows: cf.add(f'{r["contest_id"]}/{r["index"]}')
counts["openr1_cf_test_rows"] = len(rows)
# SWE-bench test / lite / verified / dev instance lists (exclusion only)
for repo, fn in [("princeton-nlp/SWE-bench", "data/test-00000-of-00001.parquet"), ("princeton-nlp/SWE-bench", "data/dev-00000-of-00001.parquet"),
                 ("SWE-bench/SWE-bench_Verified", "data/test-00000-of-00001.parquet"), ("SWE-bench/SWE-bench_Lite", "data/test-00000-of-00001.parquet"),
                 ("SWE-bench/SWE-bench_Lite", "data/dev-00000-of-00001.parquet")]:
    rows = list(iter_pq(dl(repo, fn), ["instance_id", "repo", "base_commit", "problem_statement"]))
    for r in rows:
        swe_ids.add(r["instance_id"]); swe_rc.add(f'{r["repo"]}@{r["base_commit"]}')
        h = stmt_fp(r["problem_statement"]);  fp.add(h) if h else None
    counts[f"swe:{repo}:{fn.split('/')[1][:4]}"] = len(rows)
json.dump(dict(stmt=sorted(fp), cf=sorted(cf), swe_ids=sorted(swe_ids), swe_repo_commit=sorted(swe_rc), counts=counts), open(OUT, "w"))
print(counts, len(fp), len(cf), len(swe_ids))
