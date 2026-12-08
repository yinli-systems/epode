"""Adapter: common-pile/stackv2_edu_filtered (= HuggingFaceTB/stack-edu with contents; mirrored read-only at /workspace/saga_foundation_100b_20261126/raw/...).
One input json.gz shard -> one norm shard (shard_tag = stack-edu-NNNN). Resumable (done markers). Input file is READ-ONLY (never deleted: it belongs to another project).
usage: adapt_stack_edu.py SHARD.json.gz [more shards] ; env MIN_INT=3 ; LANG_KEEP=path to json {language: keep_prob}"""
import gzip, json, os, sys, hashlib, collections
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normlib import ShardWriter
from code_filters import keep_file
OUT = "/opt/pretrain_next/data500b/norm/code/stack_edu"
REV = "c354dbe88469a1153e97c6a63ac50591849654de"
MIN_INT = int(os.environ.get("MIN_INT", "3")); MD_MIN_INT = int(os.environ.get("MD_MIN_INT", "4")); MIN_SCORE = float(os.environ.get("MIN_SCORE", "0"))
LK = json.load(open(os.environ["LANG_KEEP"])) if os.environ.get("LANG_KEEP") else {}
LANGNAME = {"C++": "cpp", "C#": "csharp", "C": "c", "Markdown": "markdown", "Shell": "shell", "TypeScript": "typescript", "JavaScript": "javascript"}
SEL = (f"common-pile/stackv2_edu_filtered (stack-edu scores): int_score>={MIN_INT} (Markdown: >={MD_MIN_INT}), score>={MIN_SCORE}, license_type=permissive, not is_generated/is_vendor, "
       "code_filters.keep_file (80..300k chars, no vendor path / generated marker / long lines / low alpha / benchmark-named repo), per-language keep prob from LANG_KEEP (by blob-id hash)")

def hprob(s): return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF

def run(path):
    tag = os.path.basename(path).split(".")[0]
    if ShardWriter.is_done(OUT, tag): print("skip", tag); return
    w = ShardWriter(OUT, "stack_edu", "code", "permissive (per-file, see meta.license)", "common-pile/stackv2_edu_filtered", "default", REV, SEL, tag)
    drop = collections.Counter(); n = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            d = json.loads(line); m = d["metadata"]; n += 1
            if d["int_score"] < (MD_MIN_INT if m["language"] == "Markdown" else MIN_INT) or d["score"] < MIN_SCORE: drop["score"] += 1; continue
            if m["license_type"] != "permissive": drop["license"] += 1; continue
            if m["is_generated"] or m["is_vendor"]: drop["gen_vendor_flag"] += 1; continue
            lang = m["language"]
            if hprob(m["blob_id"]) >= LK.get(lang, 1.0): drop["lang_sample"] += 1; continue
            ok, why = keep_file(d["text"], m["path"], m["repo_name"], ext=m.get("extension"), allow_ext=("txt",) if False else ())
            if not ok: drop[why] += 1; continue
            doc = lang == "Markdown"
            ln = "en" if doc else "code:" + LANGNAME.get(lang, lang.lower().replace(" ", "_"))
            w.add(d["text"], ln, orig_id=m["blob_id"], url=m.get("url"),
                  meta=dict(repo=m["repo_name"], path=m["path"], language=lang, stars=m["star_events_count"], forks=m["fork_events_count"], licenses=m["detected_licenses"],
                            license_type=m["license_type"], edu_score=d["score"], edu_int=d["int_score"], branch=m["branch_name"], revision_id=m["revision_id"],
                            snapshot_id=m["snapshot_id"], length_bytes=m["length_bytes"], **({"kind": "doc"} if doc else {})))
    w.reject(sum(drop.values()))
    w.close()
    print("done", tag, "in", n, "kept", w.stats["docs"], dict(drop), flush=True)

if __name__ == "__main__":
    for p in sys.argv[1:]: run(p)
