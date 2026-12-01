#!/usr/bin/env python3
"""inprogress_dups.py CHUNK - exact duplicate documents INSIDE a reel chunk that is still being built (finished parts only), audit 2026-12-01.
Follow-up to zh_leak_check.py: zh held-out docs written by the zh_c001 build are token-identical to docs inside zh_c001. READ-ONLY.
(hash helpers copied from zh_leak_check.py)

zh_leak_check.py - follow-up to verify_reels_fast.py (audit 2026-12-01): 434 zh held-out docs are byte-identical (token-identical) to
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


C = sys.argv[1]; parts = sorted(glob.glob(f"{R}/{C}/part-*.u16")); per = []; allk = []
for p in parts:
    k = as_void(chunk_keys([p])); allk.append(k); per.append(len(k))
v = np.concatenate(allk); u, first, cnt = np.unique(v, return_index=True, return_counts=True)
dup = len(v) - len(u); pid = np.repeat(np.arange(len(parts)), per); isdup = np.ones(len(v), bool); isdup[first] = False
out = dict(chunk=C, finished_parts=len(parts), docs=int(len(v)), exact_dup_docs=int(dup), dup_rate=round(dup / max(len(v), 1), 5),
           dup_rate_by_part=[round(float(isdup[pid == i].mean()), 5) for i in range(len(parts))], max_copies=int(cnt.max()) if len(cnt) else 0)
json.dump(out, open(f"/opt/fd1t_audit_20261201/out/INPROGRESS_DUPS_{C}.json", "w"), indent=1); print(json.dumps(out))
