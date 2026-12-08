#!/usr/bin/env python3
"""prof_stages.py NORM_SHARD N GROUP WORKDIR [PROF_N] - single-core wall time per stage on the first N docs of a norm shard
(speedup agent 2026-12-01). Stages: read(zstd+json) | filter_one | decon scan_shard | sig_shard | tok17 encode (per doc vs batch).
Then cProfile top functions of each stage on the first PROF_N docs. Writes WORKDIR/{sample,clean,decon}.jsonl.zst. Read-only on the pipeline."""
import sys, os, io, json, time, cProfile, pstats, itertools, hashlib
C = "/opt/fd1t/code"; sys.path[:0] = [f"{C}/pipeline", f"{C}/pipeline/lib", C]
import zstandard as zstd, numpy as np
src, N, G, W = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; PN = int(sys.argv[5]) if len(sys.argv) > 5 else 3000
os.makedirs(W, exist_ok=True)
def rl(p):
    return io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8", errors="replace")
def wz(p, lines):
    with open(p, "wb") as fh:
        z = zstd.ZstdCompressor(level=6, threads=1).stream_writer(fh)
        for l in lines: z.write(l.encode())
        z.close()
lines = list(itertools.islice(rl(src), N)); smp = f"{W}/sample.jsonl.zst"; wz(smp, lines)
MB = sum(len(l.encode()) for l in lines) / 1e6; T = {}
t = time.time(); recs = [json.loads(l) for l in rl(smp)]; T["read_zstd_json"] = time.time() - t
import filter_docs as F
F.LID.load(); seen = set(); kept = []
def run_filter(rs):
    seen.clear(); out = []
    for rec in rs:
        r = dict(rec); m = F.pick_mode(r, "auto", os.path.basename(src))
        reason, detail, text, qf = F.filter_one(r, m, seen)
        if not reason: r["text"] = text; r["qf"] = qf; out.append(json.dumps(r, ensure_ascii=False) + "\n")
    return out
t = time.time(); kept = run_filter(recs); T["filter"] = time.time() - t
cl = f"{W}/clean.jsonl.zst"; wz(cl, kept); open(cl + ".fdone", "w").write("ok\n")
import decontam as D
z = np.load("/opt/fd1t/decon/master_index13.npz"); D.S.grams, D.S.bench, D.S.names = z["grams"], z["bench"], z["names"]
dec = f"{W}/decon/en_web/x/clean.jsonl.zst"; os.makedirs(os.path.dirname(dec), exist_ok=True)
for f in (f"{W}/scan.npz", dec, dec + ".cdone"):
    if os.path.exists(f): os.remove(f)
t = time.time(); D.scan_shard((cl, f"{W}/scan.npz", 1, dec)); T["decon"] = time.time() - t
import neardup_join as NJ
if os.path.exists(f"{W}/sig.npz"): os.remove(f"{W}/sig.npz")
t = time.time(); NJ.sig_shard((dec, f"{W}/sig.npz")); T["sig"] = time.time() - t
from tokenizers import Tokenizer
tk = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); texts = [json.loads(l)["text"] for l in rl(dec)]
t = time.time(); a1 = [tk.encode(x, add_special_tokens=False).ids for x in texts]; T["tok_per_doc"] = time.time() - t
t = time.time(); a2 = [e.ids for e in tk.encode_batch(texts, add_special_tokens=False)]; T["tok_batch"] = time.time() - t
ntok = sum(map(len, a1))
print(json.dumps(dict(docs=len(lines), MB_in=round(MB, 1), kept=len(kept), MB_clean=round(sum(map(len, kept)) / 1e6, 1), tokens=ntok,
                      tok_equal=a1 == a2, sec={k: round(v, 1) for k, v in T.items()},
                      MB_per_s={k: round(MB / v, 2) for k, v in T.items()})))
for name, fn in (("filter", lambda: run_filter(recs[:PN])),
                 ("decon", lambda: (os.path.exists(f"{W}/scan_p.npz") and os.remove(f"{W}/scan_p.npz"), D.scan_shard((cl, f"{W}/scan_p.npz", 1, "")))),
                 ("sig", lambda: (os.path.exists(f"{W}/sig_p.npz") and os.remove(f"{W}/sig_p.npz"), NJ.sig_shard((dec, f"{W}/sig_p.npz"))))):
    pr = cProfile.Profile(); pr.enable(); fn(); pr.disable()
    print("=" * 20, name); pstats.Stats(pr).sort_stats("tottime").print_stats(14)
