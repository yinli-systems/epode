"""Scan norm/code/<source>/*.jsonl.zst (parallel over shards) -> work/code/summary_<source>.json: per language docs/bytes/chars, edu-score hist, stars buckets.
usage: summarize_code.py SOURCE [WORKERS]   then: summarize_code.py --table  (prints the combined table)"""
import sys, glob, json, os, collections
from multiprocessing import Pool
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib")
from normlib import read_shard
W = "/opt/pretrain_next/data500b/work/code"
def one(f):
    c = collections.defaultdict(lambda: [0, 0, 0])
    for r in read_shard(f):
        m = r.get("meta") or {}; k = (m.get("language") or r["lang"]) if r["lang"].startswith("code:") or m.get("language") else r["lang"] + ("/" + m["kind"] if m.get("kind") else "")
        v = c[k]; v[0] += 1; v[1] += len(r["text"].encode("utf-8")); v[2] += len(r["text"])
    return dict(c)
if __name__ == "__main__":
    if sys.argv[1] == "--table":
        tot = collections.defaultdict(lambda: [0, 0, 0]); rows = []
        for f in sorted(glob.glob(W + "/summary_*.json")):
            s = json.load(open(f)); n = os.path.basename(f)[8:-5]; d = sum(v[0] for v in s.values()); b = sum(v[1] for v in s.values()); ch = sum(v[2] for v in s.values())
            rows.append((n, d, b, ch))
            for k, v in s.items():
                for i in range(3): tot[k][i] += v[i]
        for n, d, b, ch in rows: print(f"{n:28s} docs={d:>11,d} bytes={b/1e9:8.2f}GB chars={ch/1e9:8.2f}G  est_tok(bytes/3.5)={b/3.5/1e9:7.2f}B")
        print("TOTAL", sum(r[1] for r in rows), sum(r[2] for r in rows) / 1e9, "GB")
        for k, v in sorted(tot.items(), key=lambda kv: -kv[1][1])[:40]: print(f"  {k:28s} {v[0]:>11,d} {v[1]/1e9:8.2f}GB")
        sys.exit()
    src = sys.argv[1]; wk = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    files = sorted(glob.glob(f"/opt/pretrain_next/data500b/norm/code/{src}/*.jsonl.zst"))
    out = collections.defaultdict(lambda: [0, 0, 0])
    with Pool(wk) as p:
        for d in p.imap_unordered(one, files):
            for k, v in d.items():
                for i in range(3): out[k][i] += v[i]
    json.dump(out, open(f"{W}/summary_{src}.json", "w"), indent=1); print(src, len(files), "files", sum(v[0] for v in out.values()), "docs")
