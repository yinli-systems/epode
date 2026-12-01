#!/usr/bin/env python3
"""ingest_hf.py - HF repo files -> normlib shards (DATA_SPEC §2) under /opt/fd1t/norm/<group>/<source>/. Streaming per file, resumable,
raw file deleted right after its shard is written.

  ingest_hf.py probe SRC                 # first file: columns, 3 rows, numeric field quantiles
  ingest_hf.py list SRC                  # matching files + total size
  ingest_hf.py run SRC [--procs 12] [--max-files N] [--every K]   # --every K: take every K-th file (uniform subsample of a huge pool)
Env: HF_HOME=/opt/fd1t/hf_home, HF_TOKEN_PATH=<existing login token file> (token is never read or printed by this script).
"""
import argparse, fnmatch, gzip, io, json, os, sys, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pipeline", "lib")); sys.path.insert(0, HERE)
from normlib import ShardWriter  # noqa
from sources import S  # noqa
R = os.environ.get("FD1T_ROOT", "/opt/fd1t")
# per-source HF login (2026-12-01): a source may name its own token FILE (token_path); set before huggingface_hub is imported anywhere
# (it is imported lazily inside functions), inherited by the worker processes. The token itself is never read or printed here.
if len(sys.argv) > 2 and sys.argv[2] in S and S[sys.argv[2]].get("token_path"):
    os.environ["HF_TOKEN_PATH"] = S[sys.argv[2]]["token_path"]; os.environ.pop("HF_TOKEN", None)


def files_of(src):
    c = S[src]
    if c.get("cc_paths"):                                   # Common Crawl hosted (data.commoncrawl.org), e.g. Nemotron-CC v1
        import gzip as _gz
        lst = [l.strip() for l in _gz.open(c["cc_paths"], "rt") if any(p in l for p in c["pat"])]
        return [(p, 0) for p in sorted(lst)]
    from huggingface_hub import HfApi
    api = HfApi()
    out = []
    for f in api.list_repo_tree(c["repo"], repo_type="dataset", recursive=True):
        if not hasattr(f, "size") or f.path.startswith("."):
            continue
        if any(fnmatch.fnmatch(f.path, p) for p in c["pat"]) and f.path.endswith((".parquet", ".jsonl", ".jsonl.gz", ".json.gz", ".jsonl.zst", ".jsonl.zstd", ".json")):
            out.append((f.path, f.size))
    return sorted(out)


def rows(path):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for b in pf.iter_batches(batch_size=1000):
            yield from b.to_pylist()
        return
    if path.endswith((".zst", ".zstd")):
        import zstandard as zstd
        fh = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(path, "rb")), encoding="utf-8")
    elif path.endswith(".gz"):
        fh = gzip.open(path, "rt", encoding="utf-8")
    else:
        fh = open(path, encoding="utf-8")
    for l in fh:
        if l.strip():
            yield json.loads(l)


def fetch(src, rel):
    d = f"{R}/raw/{src}"
    if S[src].get("cc_paths"):                              # plain HTTPS with retries/backoff (<= procs concurrent = polite)
        import urllib.request
        out = os.path.join(d, os.path.basename(rel)); os.makedirs(d, exist_ok=True)
        for k in range(8):
            try:
                urllib.request.urlretrieve("https://data.commoncrawl.org/" + rel, out + ".part"); os.replace(out + ".part", out); return out
            except Exception as e:  # noqa
                print(f"retry {k} {rel}: {type(e).__name__} {str(e)[:120]}", flush=True); time.sleep(30 * (k + 1))
        raise RuntimeError(f"download failed {rel}")
    from huggingface_hub import hf_hub_download
    for k in range(6):
        try:
            return hf_hub_download(S[src]["repo"], rel, repo_type="dataset", local_dir=d)
        except Exception as e:  # noqa
            print(f"retry {k} {rel}: {type(e).__name__} {str(e)[:200]}", flush=True); time.sleep(20 * (k + 1))
    raise RuntimeError(f"download failed {rel}")


def doc_of(c, r):
    if c.get("render"):
        return c["render"](r)
    t = r.get("text") or r.get("content") or ""
    if c.get("prefix_title") and r.get("title") and not t.startswith(r["title"]):
        t = f"{r['title']}\n\n{t}"
    return t


def job(a):
    src, rel = a; c = S[src]; out = f"{R}/norm/{c['group']}/{src}"; tag = rel.replace("/", "__").rsplit(".", 1)[0]
    if ShardWriter.is_done(out, tag):
        return rel, "skip"
    try:
        p = fetch(src, rel)
    except Exception as e:  # one unavailable object must not abort the whole source; it is retried on the next run (no .done marker)
        print(f"FETCH_FAILED {rel}: {str(e)[:120]}", flush=True); return rel, "fetch_failed"
    w = ShardWriter(out, source=src, group=c["group"], license=c["license"], repo=c["repo"], selection=c["sel_desc"], shard_tag=tag)
    keep = c.get("keep"); minlen = 20 if c.get("structured") else (80 if c.get("code") else 200)
    for r in rows(p):
        t = doc_of(c, r)
        if len(t) < minlen or (keep and not keep(r)):
            w.reject(); continue
        lang = c["lang"]
        if c.get("code"):
            md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
            lang = "code:" + str(md.get("language") or r.get("program_lang") or r.get("language") or r.get("lang") or "unknown").lower()
            if md.get("is_generated") or md.get("is_vendor"):
                w.reject(); continue
        w.add(text=t, lang=lang, orig_id=r.get("id") or r.get("warc_record_id"), url=r.get("url"), meta=c["meta"](r))
    w.close()
    os.remove(p)
    return rel, "ok"


def probe(src):
    import statistics
    fl = files_of(src); print(len(fl), "files", round(sum(s for _, s in fl) / 1e9, 1), "GB"); rel = fl[0][0]; print("first", rel)
    p = fetch(src, rel); rs = []
    for i, r in enumerate(rows(p)):
        rs.append(r)
        if i >= 20000: break
    print("columns", list(rs[0].keys()))
    for r in rs[:3]:
        print(json.dumps({k: (v[:300] if isinstance(v, str) else v) for k, v in r.items()}, ensure_ascii=False, default=str)[:1500])
    for k, v in rs[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            xs = sorted(float(r.get(k) or 0) for r in rs); n = len(xs)
            print(f"  {k}: p10={xs[n//10]:.3f} p50={xs[n//2]:.3f} p90={xs[9*n//10]:.3f}")
    L = [len(doc_of(S[src], r)) for r in rs]; print("chars mean", int(statistics.mean(L)), "median", int(statistics.median(L)))
    c = S[src]
    if c.get("keep"):
        print("keep rate", sum(1 for r in rs if c["keep"](r)) / len(rs))
    os.remove(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("src")
    ap.add_argument("--procs", type=int, default=12); ap.add_argument("--max-files", type=int, default=0); ap.add_argument("--every", type=int, default=1); ap.add_argument("--offset", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "probe":
        probe(a.src); sys.exit()
    fl = files_of(a.src)
    if a.cmd == "list":
        for f, s in fl: print(s, f)
        print(len(fl), "files", round(sum(s for _, s in fl) / 1e9, 1), "GB"); sys.exit()
    fl = fl[a.offset::a.every]
    if a.max_files: fl = fl[:a.max_files]
    print(time.strftime("%H:%M:%S"), a.src, len(fl), "files", round(sum(s for _, s in fl) / 1e9, 1), "GB", flush=True)
    with Pool(a.procs) as pool:
        for i, (rel, st) in enumerate(pool.imap_unordered(job, [(a.src, f) for f, _ in fl])):
            print(time.strftime("%H:%M:%S"), i + 1, "/", len(fl), st, rel, flush=True)
    print("INGEST_DONE", a.src, flush=True)
