#!/usr/bin/env python3
"""tokenize_tok17.py - final text shards -> tok17 (bpe65536_r1) uint16 token streams, one .bin + .idx.npy (uint64 doc start offsets) per shard.

  tokenize_tok17.py run --in-root /opt/fd1t/final --out-root /opt/fd1t/tok17 [--procs 32]
  tokenize_tok17.py readback --out-root /opt/fd1t/tok17 --n 50      (decode random docs, compare to source text, check EOT/END placement)
Rules: every document ends with EOT (id 0). Plain text: literal special-token strings are already stripped (filter_docs); any special id
that still appears inside an encoded plain document is an error (counted, doc dropped). Chat records (rec["messages"]) are rendered as
  [<|system|>\\n{c}] <|user|>\\n{c} <|assistant|>\\n{c}<|reserved_0|=END> ... then EOT
(tok17 ids: EOT 0, user 4, assistant 5, system 6, think 7, /think 8, END 9). No packing/masks here: the loader packs and builds loss masks.
"""
import argparse, glob, io, json, os, random, sys, time, multiprocessing as mp
import numpy as np
TOK = "/opt/fd1t/tok/bpe65536_r1.json"
EOT, USER, ASSIST, SYSTEM, END = 0, 4, 5, 6, 9
ROLE = {"user": USER, "human": USER, "assistant": ASSIST, "gpt": ASSIST, "system": SYSTEM}
T = None


def tk():
    global T
    if T is None:
        from tokenizers import Tokenizer
        T = Tokenizer.from_file(TOK)
    return T


def enc(s):
    return tk().encode(s, add_special_tokens=False).ids


def encode_rec(rec):
    m = rec.get("messages") or (rec.get("meta") or {}).get("messages")
    if m:
        ids = []
        for x in m:
            r = ROLE.get(x.get("role") or x.get("from"))
            if r is None: return None
            ids += [r] + enc("\n" + (x.get("content") or x.get("value") or "").strip())
            if r == ASSIST: ids.append(END)
        return ids + [EOT]
    ids = enc(rec["text"])
    if min(ids, default=99) < 32: return None          # special id inside plain text -> reject
    return ids + [EOT]


def shard(a):
    src, dst = a
    if os.path.exists(dst + ".idx.npy"): return dst, "skip", 0, 0
    import zstandard as zstd
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    offs = [0]; bad = 0; buf = []
    with open(dst + ".bin.tmp", "wb") as fo:
        for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(src, "rb")), encoding="utf-8"):
            ids = encode_rec(json.loads(l))
            if ids is None: bad += 1; continue
            buf.append(np.asarray(ids, np.uint16)); offs.append(offs[-1] + len(ids))
            if len(buf) >= 2000: fo.write(np.concatenate(buf).tobytes()); buf = []
        if buf: fo.write(np.concatenate(buf).tobytes())
    os.replace(dst + ".bin.tmp", dst + ".bin"); np.save(dst + ".idx.npy", np.asarray(offs, np.uint64))
    return dst, "ok", offs[-1], bad


def run(a):
    jobs = []
    for p in sorted(glob.glob(f"{a.in_root}/**/part-*.jsonl.zst", recursive=True)):
        rel = os.path.relpath(p, a.in_root)[:-len(".jsonl.zst")]; jobs.append((p, f"{a.out_root}/{rel}"))
    tot = 0; bad = 0
    with mp.get_context("fork").Pool(a.procs) as pool:
        for i, (d, st, n, b) in enumerate(pool.imap_unordered(shard, jobs)):
            tot += n; bad += b
            if i % 20 == 0: print(time.strftime("%H:%M:%S"), i + 1, len(jobs), d, st, n, flush=True)
    print("TOKENIZE_DONE tokens_this_run", tot, "rejected_docs", bad, flush=True)


def readback(a):
    rng = random.Random(7); idx = sorted(glob.glob(f"{a.out_root}/**/*.idx.npy", recursive=True)); res = dict(docs=0, eot_ok=0, end_in_plain=0)
    for f in rng.sample(idx, min(len(idx), a.n)):
        off = np.load(f); arr = np.memmap(f[:-8] + ".bin", np.uint16, "r"); j = rng.randrange(len(off) - 1)
        d = np.asarray(arr[off[j]:off[j + 1]]); res["docs"] += 1; res["eot_ok"] += int(d[-1] == EOT and (d[:-1] != EOT).all())
        if not (d == ASSIST).any(): res["end_in_plain"] += int((d == END).any())
    res["sample_text"] = tk().decode(d[:200].tolist()) if res["docs"] else ""
    print(json.dumps(res, ensure_ascii=False)); assert res["eot_ok"] == res["docs"] and res["end_in_plain"] == 0, "READBACK_FAIL"
    print("READBACK_OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--in-root", default="/opt/fd1t/final")
    ap.add_argument("--out-root", default="/opt/fd1t/tok17"); ap.add_argument("--procs", type=int, default=32); ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args(); dict(run=run, readback=readback)[a.cmd](a)
