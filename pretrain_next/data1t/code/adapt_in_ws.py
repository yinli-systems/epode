"""in_ws (copies of /workspace inputs on the new pod) -> normlib shards in data1t/norm/<group>/<source>. One input file = one shard
tag (resumable). Deletes the input copy after a successful shard (they are my own copies). Usage: adapt_in_ws.py PROCS"""
import sys, os, glob, json, gzip, io
sys.path.insert(0, "/opt/pretrain_next/data500b/pipeline/lib")
from multiprocessing import Pool
from normlib import ShardWriter
R = "/opt/pretrain_next/data1t"; I = R + "/in_ws"
SA = I + "/saga_foundation_100b_20261126"
CAND = dict(fineweb_edu=("en_web", "en"), finemath4=("math", "en"), infiwebmath4=("math", "en"), stack_edu=("code", None),
            pes2o=("en_ref", "en"), doab=("en_ref", "en"), wiki_en=("en_ref", "en"), wiki_zh=("zh", "zh"),
            libretexts=("en_ref", "en"), pressbooks=("en_ref", "en"))
def jobs():
    for c, (g, l) in CAND.items():
        for f in glob.glob(f"{SA}/candidates/{c}/*/documents.jsonl.gz"):
            yield ("cand", f, g, f"cand_{c}", l, "see CANDIDATE_SHARD.json", "saga_foundation_100b candidates/" + c)
    for f in glob.glob(f"{SA}/raw/HuggingFaceFW__fineweb-edu/*/data/*/*.parquet"):
        yield ("pq", f, "en_web", "raw_fineweb_edu", "en", "odc-by", "HuggingFaceFW/fineweb-edu")
    for f in glob.glob(f"{SA}/raw/HuggingFaceTB__finemath/*/*/*.parquet"):
        yield ("pq", f, "math", "raw_" + f.split("/")[-2].replace("-", "_"), "en", "odc-by", "HuggingFaceTB/finemath")
    for f in glob.glob(f"{SA}/raw/wikimedia__wikipedia/*/*/*.parquet"):
        lang = f.split("/")[-2].split(".")[-1]
        yield ("pq", f, "en_ref" if lang == "en" else "zh" if lang == "zh" else "other", f"raw_wikipedia_{lang}", lang, "cc-by-sa-4.0", "wikimedia/wikipedia")
    for f in glob.glob(f"{SA}/raw/common-pile__*/*/*.json.gz"):
        src = f.split("/")[-3].split("__")[1]
        yield ("jg", f, "code" if "stackv2" in src else "en_ref", "raw_" + src, None if "stackv2" in src else "en", "see common-pile", "common-pile/" + src)
def _held():
    SL = I + "/saga_loop"
    for f in glob.glob(f"{SL}/backup_1126/dl/synth/opencsg__chinese-cosmopedia/data/*.parquet"):
        yield ("pq", f, "zh", "held_chinese_cosmopedia", "zh", "apache-2.0", "opencsg/chinese-cosmopedia")
    for f in glob.glob(f"{SL}/old_ckpt/opt/saga_loop/dl/zh_fineweb_edu/data/*.parquet"):
        yield ("pq", f, "zh", "held_zh_fineweb_edu", "zh", "see repo (opencsg chinese-fineweb-edu)", "opencsg/chinese-fineweb-edu")
    for f in glob.glob(f"{SL}/old_ckpt/opt/saga_loop/dl/wiki_*/20231101.*/*.parquet"):
        lang = f.split("/")[-2].split(".")[-1]
        yield ("pq", f, "en_ref" if lang == "en" else "zh", f"held_wikipedia_{lang}", lang, "cc-by-sa-4.0", "wikimedia/wikipedia 20231101")
    for f in glob.glob(f"{SL}/old_ckpt/opt/saga_loop/dl/fw2_arb_Arab/data/arb_Arab/train/*.parquet"):
        yield ("pq", f, "ar", "held_fw2_arb", "ar", "odc-by", "HuggingFaceFW/fineweb-2 arb_Arab")
    # ChatQA2-Long-SFT and Nemotron-SFT-IF-Chat are chat data: kept as-is for the mid-training chat build (not adapted here)
def rows(kind, f):
    if kind == "pq":
        import pyarrow.parquet as pq
        for b in pq.ParquetFile(f).iter_batches(batch_size=2000):
            yield from b.to_pylist()
    else:
        for l in io.TextIOWrapper(gzip.open(f), encoding="utf-8", errors="replace"):
            yield json.loads(l)
def codelang(r):
    m = r.get("metadata") or r.get("document_metadata") or {}
    lg = (m.get("language") or m.get("lang") or r.get("language") or "unknown") if isinstance(m, dict) else "unknown"
    return "code:" + str(lg).lower()
def complete(kind, f):
    import hashlib
    if kind == "cand":
        m = os.path.join(os.path.dirname(f), "CANDIDATE_SHARD.json")
        if not os.path.exists(m): return False
        want = [p["sha256"] for p in json.load(open(m))["payloads"] if p["relpath"].endswith("documents.jsonl.gz")][0]
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
        return h.hexdigest() == want
    return True   # parquet footer / gzip stream errors are caught in job()
def job(a):
    try: return _job(a)
    except Exception as e: return f"SKIP {a[1]} {type(e).__name__} {str(e)[:80]}"
def _job(a):
    kind, f, g, src, lang, lic, repo = a
    if not complete(kind, f): return f"INCOMPLETE {f}"
    out = f"{R}/norm/{g}/{src}"; tag = os.path.relpath(f, I).replace("/", "_")[-120:]
    if ShardWriter.is_done(out, tag): return src
    w = ShardWriter(out, source=src, group=g, license=lic, repo=repo, selection="data1t in_ws", shard_tag=tag)
    for r in rows(kind, f):
        t = r.get("text") or ""
        if len(t) < 100: w.reject(); continue
        meta = {k: r[k] for k in ("score", "int_score", "category", "source_id") if k in r and not isinstance(r[k], (dict, list))}
        w.add(text=t, lang=lang or codelang(r), orig_id=str(r.get("id") or r.get("doc_id") or ""), url=r.get("url"), meta=meta)
    w.close(); os.remove(f)
    return src
if __name__ == "__main__":
    J = list(jobs()) + list(_held()); print("inputs", len(J), flush=True)
    with Pool(int(sys.argv[1])) as p:
        for i, s in enumerate(p.imap_unordered(job, J)): print(i + 1, len(J), s, flush=True)
