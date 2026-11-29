"""Adapter: bigcode/starcoderdata (gated-auto, access verified). One parquet file -> one norm shard. Raw file is downloaded, normalised, deleted.
usage: adapt_starcoderdata.py <dir/lang/train-0000X-of-0000Y.parquet> ...   (path inside the repo)
env: STARS_MIN (default 20), STARS_MIN_RARE (5), RARE=comma list of dirs that use the lower bar, KEEP_PROB json {dir: prob}
Notes: content may start with '<reponame>R\\n<filename>P\\n<gh_stars>N\\n' control lines (StarCoder training format) -> parsed into meta and stripped.
The dataset has no per-file licence column (The Stack v1 permissive-licence filter was applied upstream); recorded as such."""
import os, sys, json, re, hashlib, collections, ast
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from normlib import ShardWriter
from code_filters import keep_file
OUT = "/opt/pretrain_next/data500b/norm/code/starcoderdata"; RAW = "/opt/pretrain_next/data500b/raw/code/starcoderdata"
REV = os.environ.get("SC_REV", "")
STARS = int(os.environ.get("STARS_MIN", "20")); STARS_RARE = int(os.environ.get("STARS_MIN_RARE", "5"))
RARE = set(os.environ.get("RARE", "").split(",")) - {""}
KP = json.load(open(os.environ["KEEP_PROB"])) if os.environ.get("KEEP_PROB") else {}
LANG = {"c-sharp": "csharp", "c": "c", "cpp": "cpp", "javascript": "javascript", "typescript": "typescript", "java": "java", "python": "python", "go": "go", "rust": "rust",
        "shell": "shell", "sql": "sql", "kotlin": "kotlin", "ruby": "ruby", "php": "php", "scala": "scala", "lua": "lua", "r": "r", "julia": "julia", "haskell": "haskell",
        "markdown": "markdown", "restructuredtext": "rst", "jupyter-scripts-dedup-filtered": "python", "jupyter-structured-clean-dedup": "python"}
SEL = (f"bigcode/starcoderdata: max_stars_count>={STARS} ({STARS_RARE} for {sorted(RARE)}), code_filters.keep_file, StarCoder control-tag header stripped, per-language keep prob {KP}")
def strip_hdr(t):
    """remove leading StarCoder control tags (<reponame>R, <filename>P, <gh_stars>N in any of the observed layouts)"""
    for _ in range(4):
        if t.startswith("<reponame>"):
            c = [x for x in (t.find("<gh_stars>"), t.find("\n")) if x >= 0]; j = min(c) if c else len(t); t = t[j:]
            if t.startswith("\n"): t = t[1:]
        elif t.startswith("<filename>") or t.startswith("<gh_stars>"):
            j = t.find("\n"); t = t[j + 1:] if j >= 0 else ""
        else: break
    return t
def hprob(s): return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF

def run(rel):
    d = rel.split("/")[0]; tag = rel.replace("/", "_").replace(".parquet", "")
    if ShardWriter.is_done(OUT, tag): print("skip", tag); return
    p = hf_hub_download("bigcode/starcoderdata", rel, repo_type="dataset", local_dir=RAW)
    w = ShardWriter(OUT, "starcoderdata", "code", "permissive (upstream Stack v1 licence filter; no per-file licence field)", "bigcode/starcoderdata", d, REV, SEL, tag)
    drop = collections.Counter(); n = 0; pyfail = pyn = 0
    f = pq.ParquetFile(p); thr = STARS_RARE if d in RARE else STARS
    import numpy as np
    for i in range(f.metadata.num_row_groups):
        tbl = f.read_row_group(i); stars = np.nan_to_num(tbl["max_stars_count"].to_numpy(zero_copy_only=False).astype("float64"), nan=0)
        idx = np.nonzero(stars >= thr)[0]; n += len(stars); drop["stars"] += len(stars) - len(idx)
        for r in tbl.take(idx).to_pylist():
            text = r["content"]; repo = r["max_stars_repo_name"]; path = r["max_stars_repo_path"]
            text = strip_hdr(text)
            if "<reponame>" in text[:300] or "<gh_stars>" in text[:300] or "<filename>" in text[:300]: drop["tag_residue"] += 1; continue
            if hprob(repo + path) >= KP.get(d, 1.0): drop["lang_sample"] += 1; continue
            ok, why = keep_file(text, path, repo)
            if not ok: drop[why] += 1; continue
            if LANG.get(d) == "python" and not d.startswith("jupyter") and hprob("ast" + repo + path) < 0.02:
                pyn += 1
                try: ast.parse(text)
                except Exception: pyfail += 1
            kind_doc = d in ("markdown", "restructuredtext")
            lang = "en" if kind_doc else "code:" + LANG.get(d, d)
            w.add(text, lang, orig_id=f"{d}/{r['id']}" if not repo else hashlib.sha1((repo + "\0" + path).encode()).hexdigest()[:20],
                  meta=dict(repo=repo, path=path, language=d, stars=r["max_stars_count"], **({"kind": "doc"} if kind_doc else {})))
    w.reject(sum(drop.values())); w.close(); os.remove(p)
    print("done", tag, "in", n, "kept", w.stats["docs"], "bytes", w.stats["bytes"], dict(drop), "py_ast_fail", pyfail, "/", pyn, flush=True)
if __name__ == "__main__":
    for rel in sys.argv[1:]: run(rel)
