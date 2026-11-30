#!/usr/bin/env python3
"""epode_post.py - on the Epode pod: for every finished clean shard (/opt/fd1t_e/clean/<g>/<s>/part-*.jsonl.zst + .fdone):
decontam (master_index13, strict for benchmark items, >=20 grams for held-out LM docs; materialized to decon/text/<g>/<s>/) then MinHash
signature (dedup/sig/<g>__<s>__<shard>.npz). Loops every 3 min; resumable (skips shards whose outputs exist). nice 19, --procs workers.
  epode_post.py --procs 32
"""
import argparse, glob, json, os, sys, time, collections, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "pipeline")); sys.path.insert(0, os.path.join(HERE, "pipeline", "lib"))
import numpy as np
import decontam as D, neardup_join as ND
M = {}; MODELS = "/opt/pretrain_next/data1t_v2/clf_r1"
E = "/opt/fd1t_e"; IDX = f"{E}/decon/master_index13.npz"


def work(p):
    g, s, b = p.split("/")[-3], p.split("/")[-2], os.path.basename(p)
    sc = f"{E}/decon/scan/{g}__{s}__{b}.npz"; mat = f"{E}/decon/text/{g}/{s}/{b}"
    r = D.scan_shard((p, sc, 1, mat)) if not os.path.exists(mat + ".cdone") else (sc, "skip", None)
    info = r[2]
    if info:
        with open(f"{E}/decon/scan/{g}__{s}__{b}.info.json", "w") as fo: json.dump(dict(dropped=r[1], **info), fo, ensure_ascii=False)
    sg = f"{E}/dedup/sig/{g}__{s}__{b}.npz"
    if not os.path.exists(sg): ND.sig_shard((mat, sg))
    qp = f"{E}/qs/{g}__{s}__{b}.qs.npy"                 # classifier score per decon-kept doc (same order as decon/text shard)
    if not os.path.exists(qp) and os.path.exists(MODELS):
        import io, zstandard as zstd
        from clf_v2 import feats
        key = "code" if g == "code" else "math" if g == "math" else "zh" if g == "zh" else "en"
        if key not in M:
            import fasttext; M[key] = fasttext.load_model(f"{MODELS}/{key}.bin")
        q = []; nb = []
        for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(mat, "rb")), encoding="utf-8"):
            t = json.loads(l)["text"]; nb.append(len(t.encode())); ls, ps = M[key].predict(feats(t).replace("\n", " "), k=10)
            q.append(sum(int(x[9:]) * y for x, y in zip(ls, ps)) / max(1e-9, sum(ps)))
        np.save(qp[:-7] + ".bytes.npy", np.asarray(nb, np.int64))
        np.save(qp + ".tmp.npy", np.asarray(q, np.float16)); os.replace(qp + ".tmp.npy", qp)
    return p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=32); a = ap.parse_args()
    for d in ("decon/scan", "decon/text", "dedup/sig", "qs"): os.makedirs(f"{E}/{d}", exist_ok=True)
    z = np.load(IDX); D.S.grams, D.S.bench, D.S.names = z["grams"], z["bench"], z["names"]   # loaded once, shared by forked workers
    while not os.path.exists(f"{E}/logs/post_stop"):
        todo = [p for p in sorted(glob.glob(f"{E}/clean/*/*/part-*.jsonl.zst")) if os.path.exists(p + ".fdone")
                and not os.path.exists(f"{E}/qs/{p.split('/')[-3]}__{p.split('/')[-2]}__{os.path.basename(p)}.qs.npy")]
        if todo:
            with mp.get_context("fork").Pool(min(a.procs, len(todo))) as pool:
                for i, p in enumerate(pool.imap_unordered(work, todo)):
                    print(time.strftime("%H:%M:%S"), i + 1, len(todo), p, flush=True)
        time.sleep(180)


if __name__ == "__main__":
    main()
