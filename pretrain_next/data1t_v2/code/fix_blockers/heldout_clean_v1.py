#!/usr/bin/env python3
"""heldout_clean_v1.py - build a CLEAN, FROZEN held-out set (fix_blockers 2026-12-01, task 2). Never modifies reels_s1/heldout/*.jsonl.

Root cause of the zh leak (see FIX_BLOCKERS_20261201_zh.md §2): dedup_group.sh re-clusters the WHOLE group, including shards already packed
into reels; when a later-signed source outranks an already-packed one (zh: cci3_hq before cci4_zh_high in dedup_priority.txt), the cluster
representative moves into the NEW shard, so twins of already-trained documents come back as "kept". For training docs the persistent
cross-document paragraph Bloom (text_clean.para_dedup) silently removes most of them (zh_c001 para_dup 3.2% of docs vs 0.45% in zh_c000),
but build_reels.py splits the held-out docs off BEFORE para_dedup, so held-out twins of trained docs are written intact.

Steps:
 keys  : exact per-document keys of every reels chunk (two independent 64-bit polynomial hashes over token ids + length, the hash of the
         readiness audit's verify_reels_fast.py) -> <out>/dockeys/<chunk>.npz (keys, part, start). Finished parts only; resumable.
 clean : every reels_s1/heldout/<domain>.jsonl line is DROPPED if
           (1) its token sequence [EOT]+encode(text) equals a reels document (any chunk), or
           (2) prose domains (en_web/en_ref/zh groups): >= 50% of its characters sit in >= 60-char paragraphs already in the group's
               training paragraph Bloom (/opt/fd1t/dedup_para/<group>.bloom, opened READ-ONLY; same normalisation as para_dedup), or
           (3) the decon v2 rule (decon_v2_scan_reels.doc_hits) would drop it, or
           (4) it repeats an earlier held-out line exactly.
         Survivors are shuffled (seed 20261201) so the trainer's first KF_VAL_DOCS lines are a random sample, written to
         <out>/heldout_v1/<domain>.jsonl (JSON strings, the KF_VAL_DIR format) + HELDOUT_V1_REPORT.json.
  heldout_clean_v1.py keys [--chunks a,b]   |   heldout_clean_v1.py clean
"""
import argparse, glob, hashlib, json, os, re, sys, time, collections
os.environ.setdefault("RAYON_NUM_THREADS", "2"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
R = "/opt/fd1t/reels_s1"; OUT = "/opt/fd1t/fix_blockers"; EOT = 0
DOM2G = dict(nemohq="en_web", dclm="en_web", fwedu4="en_web", web_misc="en_web", web_syn="en_web", wiki="en_ref", sci="en_ref", ref_long="en_ref",
             bench_train="en_ref", se="en_ref", zh="zh", zh_ref="zh", zh_syn="zh")
rng0 = np.random.default_rng(20261201)
T1 = rng0.integers(1, 2**63, size=65536, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
T2 = rng0.integers(1, 2**63, size=65536, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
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


def part_keys(path, block=96_000_000):
    a = np.memmap(path, np.uint16, "r"); e = np.flatnonzero(a == EOT); bnd = np.r_[e, len(a)]; i0 = 0; K = []
    while i0 < len(e):
        s0 = e[i0]; i1 = max(int(np.searchsorted(e, s0 + block)), i0 + 1); x = np.asarray(a[s0:bnd[i1]]); st = e[i0:i1] - s0
        h1, h2 = hash_docs(x, st); ln = (bnd[i0 + 1:i1 + 1] - e[i0:i1] - 1).astype(np.uint64)
        K.append(np.stack([h1, h2 ^ (ln * np.uint64(0x9E3779B97F4A7C15))], 1)); i0 = i1
    return (np.concatenate(K) if K else np.zeros((0, 2), np.uint64)), e.astype(np.int64)


def cmd_keys(a):
    os.makedirs(f"{OUT}/dockeys", exist_ok=True)
    chunks = a.chunks.split(",") if a.chunks else sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{R}/*/part-0000.u16"))
    for c in chunks:
        parts = sorted(glob.glob(f"{R}/{c}/part-*.u16")); done = os.path.exists(f"{R}/{c}/CHUNK.json")
        dst = f"{OUT}/dockeys/{c}.npz"
        if os.path.exists(dst):
            z = np.load(dst)
            if bool(z["complete"]) and int(z["nparts"]) == len(parts): continue
        t0 = time.time(); K = []; P = []; S = []
        for i, p in enumerate(parts):
            k, e = part_keys(p); K.append(k); P.append(np.full(len(k), i, np.int32)); S.append(e)
        K = np.concatenate(K) if K else np.zeros((0, 2), np.uint64)
        np.savez(dst + ".tmp.npz", keys=K, part=np.concatenate(P) if P else np.zeros(0, np.int32), start=np.concatenate(S) if S else np.zeros(0, np.int64),
                 nparts=len(parts), complete=done)
        os.replace(dst + ".tmp.npz", dst)
        print(time.strftime("%H:%M:%S"), "KEYS", c, "parts", len(parts), "docs", len(K), "complete", done, round(time.time() - t0, 1), "s", flush=True)


def as_void(K): return np.ascontiguousarray(K).view(np.dtype((np.void, 16))).ravel()


class BloomRO:
    BITS = 1 << 36; K = 4
    def __init__(self, path): self.m = np.memmap(path, dtype=np.uint8, mode="r", shape=(self.BITS // 8,))
    def seen(self, key):
        d = hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()
        h1 = int.from_bytes(d[:8], "little"); h2 = int.from_bytes(d[8:], "little") | 1
        for i in range(self.K):
            ix = (h1 + i * h2) % self.BITS
            if not (self.m[ix >> 3] & (1 << (ix & 7))): return False
        return True


_WS = re.compile(r"\s+")


def para_seen_frac(text, bloom):
    seen = 0
    for p in text.split("\n"):
        k = _WS.sub(" ", p.strip().lower())
        if len(k) >= 60 and bloom.seen(k): seen += len(p)
    return seen / max(1, len(text))


def cmd_clean(a):
    sys.path.insert(0, f"/opt/fd1t/code/fix_blockers"); import decon_v2_scan_reels as DV
    from tokenizers import Tokenizer
    DV.load_index(); tk = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
    kf = sorted(glob.glob(f"{OUT}/dockeys/*.npz")); allk = np.concatenate([np.load(f)["keys"] for f in kf]); V = np.unique(as_void(allk))
    incomplete = [os.path.basename(f)[:-4] for f in kf if not bool(np.load(f)["complete"])]
    os.makedirs(f"{OUT}/heldout_v1", exist_ok=True); blooms = {}; rep = dict(created_utc=time.strftime("%FT%TZ", time.gmtime()), reels_docs_hashed=int(len(allk)),
                                                                           chunks_hashed=[os.path.basename(f)[:-4] for f in kf], chunks_incomplete=incomplete, domains={})
    for f in sorted(glob.glob(f"{R}/heldout/*.jsonl")):
        d = os.path.basename(f)[:-6]; lines = [l for l in open(f) if l.strip()]
        if not lines: continue
        texts = [json.loads(l) for l in lines]
        enc = tk.encode_batch(texts, add_special_tokens=False)
        ids = [[EOT] + e.ids for e in enc]; x = np.concatenate([np.asarray(i, np.uint16) for i in ids])
        ln = np.asarray([len(i) - 1 for i in ids], np.uint64); st = np.r_[0, np.cumsum(ln + 1)[:-1]].astype(np.int64)
        h1, h2 = hash_docs(x, st); vh = as_void(np.stack([h1, h2 ^ (ln * np.uint64(0x9E3779B97F4A7C15))], 1))
        exact = np.isin(vh, V)
        g = DOM2G.get(d); bl = None
        if g and os.path.exists(f"/opt/fd1t/dedup_para/{g}.bloom"):
            bl = blooms.setdefault(g, BloomRO(f"/opt/fd1t/dedup_para/{g}.bloom"))
        seen_first = set(); keep = []; why = collections.Counter(); cache = {}
        for i, t in enumerate(texts):
            if exact[i]: why["exact_in_reels"] += 1; continue
            if bl is not None and para_seen_frac(t, bl) >= 0.5: why["para_seen_ge50"] += 1; continue
            if DV.doc_hits(t, cache)[0]: why["decon_v2"] += 1; continue
            if vh[i].tobytes() in seen_first: why["dup_in_heldout"] += 1; continue
            seen_first.add(vh[i].tobytes()); keep.append(i)
        order = np.random.default_rng(20261201).permutation(len(keep))
        with open(f"{OUT}/heldout_v1/{d}.jsonl.tmp", "w") as w:
            for j in order: w.write(lines[keep[j]] if lines[keep[j]].endswith("\n") else lines[keep[j]] + "\n")
        os.replace(f"{OUT}/heldout_v1/{d}.jsonl.tmp", f"{OUT}/heldout_v1/{d}.jsonl")
        rep["domains"][d] = dict(lines=len(lines), kept=len(keep), dropped=dict(why), drop_rate=round(1 - len(keep) / len(lines), 5), bloom_group=g if bl else None)
        print(time.strftime("%H:%M:%S"), d, json.dumps(rep["domains"][d]), flush=True)
    json.dump(rep, open(f"{OUT}/heldout_v1/HELDOUT_V1_REPORT.json", "w"), indent=1)
    print("HELDOUT_V1_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["keys", "clean"]); ap.add_argument("--chunks", default=""); a = ap.parse_args()
    cmd_keys(a) if a.cmd == "keys" else cmd_clean(a)
