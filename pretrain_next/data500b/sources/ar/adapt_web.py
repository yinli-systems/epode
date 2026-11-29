"""Arabic web adapter (group ar): fineweb-2 arb_Arab, HPLT2.0_cleaned ara_Arab, ArabicWeb24 -> norm/ar/<source>.
usage: adapt_web.py <fw2|hplt|aw24> <repo-relative file> [file ...]      (one input file -> one shard tag; done-markers make restarts skip finished files)
Pre-selection (DATA_SPEC 3.2): dataset's own score (fw2 language_score>=0.9; HPLT doc_scores[0]>=8.0 and lang prob; aw24 language_score>=0.9),
q_ar fastText quality score >= QMIN (stored in meta.q so the final threshold can be chosen from yield curves), arlib trivial rejects. Text untouched."""
import os, sys, re, time, json, random
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", "/opt/hf_home"); os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
import collections, fasttext, pyarrow.parquet as pq, pyarrow.ipc as ipc
from huggingface_hub import hf_hub_download
from normlib import ShardWriter
import arlib
QMIN = 0.30
RAW = "/opt/pretrain_next/data500b/raw/ar"; NORM = "/opt/pretrain_next/data500b/norm/ar"
CFG = {"fw2": dict(repo="HuggingFaceFW/fineweb-2", lic="odc-by (FineWeb-2 card; underlying CommonCrawl terms apply)", cfg="arb_Arab"),
       "hplt": dict(repo="HPLT/HPLT2.0_cleaned", lic="cc0 (HPLT card; underlying web content terms apply)", cfg="ara_Arab_1..5"),
       "aw24": dict(repo="lightonai/ArabicWeb24", lic="odc-by", cfg="ArabicWeb24 (sentence-deduplicated v1)")}
M = fasttext.load_model(os.path.dirname(os.path.abspath(__file__)) + "/q_ar.bin")
def qscore(x):
    r = M.f.predict(re.sub(r"\s+", " ", x[:1500]) + "\n", 2, 0.0, "strict")
    return dict((l, p) for p, l in r).get("__label__good", 0.0)
dom_re = re.compile(r"https?://(?:www\.|m\.)?([^/:?#]+)")

def rows(src, path):
    if src == "fw2":
        pf = pq.ParquetFile(path)
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=["text", "id", "url", "date", "language_score", "minhash_cluster_size", "dump"]).to_pylist()
            for r in t:
                if r["language_score"] < 0.9: continue
                yield r["text"], r["id"], r["url"], dict(date=r["date"], language_score=round(r["language_score"], 4), minhash_cluster_size=r["minhash_cluster_size"], dump=r["dump"])
    elif src == "hplt":
        pf = pq.ParquetFile(path)
        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g, columns=["text", "id", "u", "ts", "doc_scores", "lang", "prob", "collection"]).to_pylist():
                ds = r["doc_scores"]
                if not ds or ds[0] < 8.0: continue
                if not r["lang"] or r["lang"][0] != "ara_Arab" or r["prob"][0] < 0.9: continue
                yield r["text"], r["id"], r["u"], dict(date=str(r["ts"]), hplt_doc_score=round(ds[0], 2), hplt_mean_score=round(sum(ds) / len(ds), 2), collection=r["collection"])
    else:
        try: rd = ipc.open_stream(path)
        except Exception: rd = ipc.open_file(path)
        for b in (rd if hasattr(rd, "__iter__") and not hasattr(rd, "num_record_batches") else (rd.get_batch(i) for i in range(rd.num_record_batches))):
            if hasattr(b, "batch"): b = b.batch
            for r in b.to_pylist():
                m = r["metadata"]
                if m["labels"]["language_score"] < 0.9: continue
                yield r["text"], r["id"], m["source"], dict(date=str(m["date"]), language_score=round(m["labels"]["language_score"], 4), token_count=m["token_count"])

def main():
    src, files = sys.argv[1], sys.argv[2:]
    c = CFG[src]; out = f"{NORM}/{src}"
    for rel in files:
        tag = rel.replace("/", "_").replace(".parquet", "").replace(".arrow", "")
        if ShardWriter.is_done(out, tag): print("skip", tag, flush=True); continue
        for attempt in range(6):
            try:
                path = hf_hub_download(c["repo"], rel, repo_type="dataset", local_dir=f"{RAW}/{src}"); break
            except Exception as e:
                print("download fail", rel, str(e)[:120], flush=True); time.sleep(30 * (attempt + 1) * (3 if "429" in str(e) else 1))
        else: print("GIVE UP", rel, flush=True); continue
        t0 = time.time()
        w = ShardWriter(out, source=src, group="ar", license=c["lic"], repo=c["repo"], config=c["cfg"], revision="main", shard_tag=tag,
                        selection=f"dataset score filter (see adapt_web.py) + q_ar>={QMIN} + arlib.reject_reason (min 300 chars); q stored in meta")
        why = collections.Counter(); seen = 0
        for text, id_, url, meta in rows(src, path):
            seen += 1
            if len(text) < 300: why["short"] += 1; continue
            q = qscore(text)
            if q < QMIN: why["q_low"] += 1; continue
            f = arlib.features(text); rr = arlib.reject_reason(f, url)
            if rr: why[rr] += 1; continue
            m = dict(meta, q=round(q, 4), domain=(dom_re.match(url or "") or [0, ""])[1], register="web", ends_ok=arlib.ends_ok(text), **f)
            w.add(text, "ar", orig_id=id_, url=url, meta=m)
        w.close(); os.remove(path)
        print(json.dumps(dict(tag=tag, secs=round(time.time() - t0), seen_after_score_filter=seen, kept=w.stats["docs"], chars=w.stats["chars"], why=dict(why)), ensure_ascii=False), flush=True)
main()
