"""en_web adapter: HuggingFaceFW/fineweb-edu -> norm/en_web/fineweb_edu (pre-selection only).
Selection: score >= MIN_SCORE, language_score >= 0.9, MIN_TOK <= token_count <= 100000, dumps <= LAST_DUMP (older than the
ChatGPT era; AI-written farm pages appear in 2023+ dumps, see AUDIT_fineweb_edu.md), newest remaining dump first.
Resumable: one shard_tag per input parquet file; finished tags are skipped; raw files deleted after use.
Run: taskset -c 64-255 python adapt_fineweb_edu.py  (env HF_HOME=/opt/hf_home)
"""
import os, sys, time, json, traceback
from multiprocessing import Pool
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib")
import pyarrow.parquet as pq, pyarrow.compute as pc, numpy as np
from huggingface_hub import HfApi, hf_hub_download
from normlib import ShardWriter

REPO = "HuggingFaceFW/fineweb-edu"
REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
OUT = "/opt/pretrain_next/data500b/norm/en_web/fineweb_edu"
RAW = "/opt/pretrain_next/data500b/raw/en_web/fineweb_edu"
MIN_SCORE = float(os.environ.get("MIN_SCORE", 3.5)); MIN_TOK = int(os.environ.get("MIN_TOK", 200)); MAX_TOK = 100000
LAST_DUMP = os.environ.get("LAST_DUMP", "CC-MAIN-2022-40")
NPROC = int(os.environ.get("NPROC", 14))
CAP_BYTES = int(float(os.environ.get("CAP_GB", 150)) * 1e9)   # stop starting new files above this much norm output
STOP = "/opt/pretrain_next/data500b/logs/en_web/fineweb_edu.STOP"
SLD = {"co", "com", "org", "net", "edu", "gov", "ac", "or", "ne", "go"}

def domain(url):
    try:
        h = url.split("//", 1)[-1].split("/", 1)[0].split(":")[0].lower().rstrip(".")
        p = h.split(".")
        if len(p) >= 3 and len(p[-1]) == 2 and p[-2] in SLD: return ".".join(p[-3:])
        return ".".join(p[-2:])
    except Exception:
        return ""

# Wikipedia and its mirrors belong to en_ref (encyclopedic group); cloudfront.net is a CDN host (mirrored data pages). Dropped here so nothing is duplicated.
EXCL_DOMAINS = {"wikipedia.org", "infogalactic.com", "knowpia.com", "zxc.wiki", "ipfs.io", "dweb.link", "cloudfront.net", "wikiwand.com", "wikimedia.org", "wikisource.org"}
def excluded(url, dom):
    return dom in EXCL_DOMAINS or "wikipedia_en" in url or "kiwix" in url

def out_bytes():
    return sum(e.stat().st_size for e in os.scandir(OUT) if e.name.endswith(".zst")) if os.path.isdir(OUT) else 0

def work(rel):
    tag = rel.replace("data/", "").replace(".parquet", "")
    if ShardWriter.is_done(OUT, tag): return rel, "skip", 0
    if os.path.exists(STOP) or out_bytes() > CAP_BYTES: return rel, "capstop", 0
    for att in range(4):
        try:
            p = hf_hub_download(REPO, rel, repo_type="dataset", local_dir=RAW, revision=REV); break
        except Exception as e:
            print("dl fail", rel, att, repr(e)[:150], flush=True); time.sleep(10 * (att + 1)); p = None
    if p is None: return rel, "dlfail", 0
    try:
        f = pq.ParquetFile(p)
        w = ShardWriter(OUT, "fineweb_edu", "en_web", "odc-by", REPO, "default", REV,
            f"score>={MIN_SCORE}, language_score>=0.9, {MIN_TOK}<=token_count<={MAX_TOK}, dumps<={LAST_DUMP}", tag)
        nin = 0
        for g in range(f.num_row_groups):
            t = f.read_row_group(g); nin += t.num_rows
            m = pc.and_(pc.greater_equal(t["score"], MIN_SCORE), pc.and_(pc.greater_equal(t["language_score"], 0.9),
                pc.and_(pc.greater_equal(t["token_count"], MIN_TOK), pc.less_equal(t["token_count"], MAX_TOK))))
            idx = np.flatnonzero(m.to_numpy(zero_copy_only=False))
            if len(idx) == 0: continue
            for r in t.take(__import__("pyarrow").array(idx)).to_pylist():
                dom = domain(r["url"] or "")
                if excluded(r["url"] or "", dom): w.reject(); continue
                w.add(r["text"], "en", orig_id=r["id"], url=r["url"], meta={"score": r["score"], "int_score": r["int_score"],
                    "language_score": r["language_score"], "token_count": r["token_count"], "dump": r["dump"], "date": r.get("date"),
                    "domain": dom})
        w.stats["rejected"] += nin - w.stats["docs"] - w.stats["rejected"]
        st = w.close(); os.remove(p)
        return rel, "ok", st["docs"]
    except Exception:
        traceback.print_exc(); return rel, "error", 0

if __name__ == "__main__":
    fs = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REV)
    fs = [f for f in fs if f.startswith("data/") and f.endswith(".parquet") and f.split("/")[1] <= LAST_DUMP]
    fs.sort(key=lambda f: (f.split("/")[1], f), reverse=False)
    fs.sort(key=lambda f: f.split("/")[1], reverse=True)   # newest allowed dump first
    print(time.strftime("%F %T"), "files", len(fs), "dumps", len({f.split('/')[1] for f in fs}), flush=True)
    with Pool(NPROC) as pool:
        for rel, st, n in pool.imap_unordered(work, fs):
            print(time.strftime("%F %T"), st, rel, n, flush=True)
    print("ALL DONE", flush=True)
