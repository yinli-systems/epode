#!/usr/bin/env python3
"""zh_leak_check.py - follow-up to verify_reels_fast.py (audit 2026-12-01): 434 zh held-out docs are byte-identical (token-identical) to
documents in zh_c000. Where do they come from? READ-ONLY. Hashes every doc of zh_c000 and of the FINISHED parts of zh_c001 (still being
built; parts appear atomically via os.replace), and every line of heldout/zh.jsonl, with the same exact hash as verify_reels_fast.py.
Reports: held-out hits by line range (lines < zh_c000 stats.val were written by the zh_c000 build, later lines by zh_c001),
held-out lines duplicated inside the held-out file, and zh_c001 docs that already exist in zh_c000 (cross-chunk exact duplicates)."""
import glob, json, os, sys
import numpy as np
from tokenizers import Tokenizer
R = "/opt/fd1t/reels_s1"; EOT = 0
rng = np.random.default_rng(20261201)
T1 = rng.integers(1, 2**63, size=65536, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
T2 = rng.integers(1, 2**63, size=65536, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
P1, P2 = 0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F; _TB = {}


def table(k, n):
    t = _TB.get(k)
    if t is None or len(t) < n:
        base = {"p1": P1, "p2": P2, "i1": pow(P1, -1, 2**64), "i2": pow(P2, -1, 2**64)}[k]
        m = max(n, 2 * (len(t) if t is not None else 0), 1 << 20); x = np.full(m, base, np.uint64); x[0] = 1
        with np.errstate(over="ignore"): t = np.cumprod(x, dtype=np.uint64)
        _TB[k] = t
    return t


def hash_docs(x, starts):
    n = len(x)
    with np.errstate(over="ignore"):
        h1 = np.add.reduceat(T1[x] * table("p1", n + 1)[:n], starts) * table("i1", n + 1)[starts + 1]
        h2 = np.add.reduceat(T2[x] * table("p2", n + 1)[:n], starts) * table("i2", n + 1)[starts + 1]
    return h1, h2


def chunk_keys(paths, block=96_000_000):
    K = []
    for part in paths:
        a = np.memmap(part, np.uint16, "r"); e = np.flatnonzero(a == EOT); bnd = np.r_[e, len(a)]; i0 = 0
        while i0 < len(e):
            s0 = e[i0]; i1 = max(int(np.searchsorted(e, s0 + block)), i0 + 1); x = np.asarray(a[s0:bnd[i1]]); st = e[i0:i1] - s0
            h1, h2 = hash_docs(x, st); ln = (bnd[i0 + 1:i1 + 1] - e[i0:i1] - 1).astype(np.uint64)
            K.append(np.stack([h1, h2 ^ (ln * np.uint64(0x9E3779B97F4A7C15))], 1)); i0 = i1
    K = np.concatenate(K) if K else np.zeros((0, 2), np.uint64)
    return K


def as_void(K): return np.ascontiguousarray(K).view(np.dtype((np.void, 16))).ravel()


c0 = sorted(glob.glob(f"{R}/zh_c000/part-*.u16")); c1 = sorted(glob.glob(f"{R}/zh_c001/part-*.u16"))
K0 = chunk_keys(c0); K1 = chunk_keys(c1)
tk = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
lines = open(f"{R}/heldout/zh.jsonl").read().splitlines()
ids = [[EOT] + e.ids for e in tk.encode_batch([json.loads(l) for l in lines], add_special_tokens=False)]
x = np.concatenate([np.asarray(i, np.uint16) for i in ids]); ln = np.asarray([len(i) - 1 for i in ids], np.uint64); st = np.r_[0, np.cumsum(ln + 1)[:-1]].astype(np.int64)
h1, h2 = hash_docs(x, st); KH = np.stack([h1, h2 ^ (ln * np.uint64(0x9E3779B97F4A7C15))], 1)
v0, v1, vh = as_void(K0), as_void(K1), as_void(KH)
hit0 = np.isin(vh, v0); hit1 = np.isin(vh, v1)
val0 = json.load(open(f"{R}/zh_c000/CHUNK.json"))["stats"]["val"]
u, inv, cnt = np.unique(vh, return_inverse=True, return_counts=True)
c1_in_c0 = np.isin(v1, v0)
out = dict(zh_c000_docs=int(len(v0)), zh_c001_finished_parts=len(c1), zh_c001_docs_so_far=int(len(v1)),
           zh_c001_docs_exactly_in_zh_c000=int(c1_in_c0.sum()), zh_c001_dup_rate=round(float(c1_in_c0.mean()), 5) if len(v1) else None,
           heldout_lines=len(lines), zh_c000_val_stat=val0,
           heldout_hits_in_c000_total=int(hit0.sum()), heldout_hits_in_c000_lines_lt_val0=int(hit0[:val0].sum()), heldout_hits_in_c000_lines_ge_val0=int(hit0[val0:].sum()),
           heldout_hits_in_c001=int(hit1.sum()), heldout_lines_duplicated_within_file=int((cnt[inv] > 1).sum()),
           example_hit_lines=[int(i) for i in np.flatnonzero(hit0)[:10]],
           example_texts=[json.loads(lines[i])[:160] for i in np.flatnonzero(hit0)[:3]])
json.dump(out, open("/opt/fd1t_audit_20261201/out/ZH_LEAK.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
