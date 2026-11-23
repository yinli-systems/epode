"""reel_integrity: read-only end-to-end check of a finished reel build (shards, idx, manifest, val, dedup keys)."""
import os, sys, json, hashlib, collections
from multiprocessing import Pool
import numpy as np

OUT = sys.argv[1]
EOT, VOCAB = 100257, 100277


def doc_hashes(arr, offs, lens):
    v = arr.view(np.uint8)
    return [hashlib.blake2b(v[o * 4:(o + l) * 4].tobytes(), digest_size=8).digest() for o, l in zip(offs, lens)]


def check_shard(m):
    base = f"{OUT}/shards/{m['file'][:-4]}"
    err = []
    arr = np.fromfile(base + ".bin", dtype=np.uint32)
    z = np.load(base + ".idx.npz")
    offs, lens, src = z["offset"].astype(np.int64), z["length"].astype(np.int64), z["source"]
    if arr.size != m["tokens"]: err.append(f"bin tokens {arr.size} != manifest {m['tokens']}")
    if len(lens) != m["docs"]: err.append(f"idx docs {len(lens)} != manifest {m['docs']}")
    if lens.sum() != arr.size: err.append("idx length sum != bin size")
    if offs[0] != 0 or not np.array_equal(offs[1:], np.cumsum(lens)[:-1]): err.append("offsets not contiguous")
    if not (arr[offs] == EOT).all(): err.append("doc without EOT prefix")
    if (arr == EOT).sum() != len(lens): err.append(f"stray EOT inside docs: {(arr == EOT).sum() - len(lens)}")
    if arr.max() >= VOCAB: err.append(f"token id {arr.max()} >= vocab")
    if (lens < 2).any(): err.append(f"{(lens < 2).sum()} empty docs")
    inv = {v: k for k, v in m["source_ids"].items()}
    by = collections.Counter()
    np.add.at(cnt := np.zeros(256, np.int64), src, lens)
    for s in np.nonzero(cnt)[0]: by[inv[int(s)]] = int(cnt[s])
    if dict(by) != {k: v for k, v in m["tokens_by_source"].items() if v}: err.append("per-source tokens != manifest")
    k = np.load(f"{OUT}/dedup/keys_{m['shard']:05d}.npz")
    return m["shard"], err, doc_hashes(arr, offs, lens), k["sha"], int(lens.max()), int(np.median(lens))


def val_docs(path):
    arr = np.fromfile(path, dtype=np.uint32)
    st = np.nonzero(arr == EOT)[0]
    lens = np.diff(np.append(st, arr.size))
    return os.path.basename(path)[:-4], arr.size, int(st[0] == 0) if st.size else 0, doc_hashes(arr, st, lens)


if __name__ == "__main__":
    man = [json.loads(l) for l in open(f"{OUT}/manifest.jsonl")]
    state = json.load(open(f"{OUT}/state.json"))
    rep = dict(shards=len(man), errors={}, next_shard=state["next_shard"])
    assert [m["shard"] for m in man] == list(range(len(man))), "manifest shard ids not 0..N-1"
    files = sorted(f for f in os.listdir(f"{OUT}/shards"))
    rep["stray_files"] = [f for f in files if not f.endswith((".bin", ".idx.npz"))]
    rep["bin_files"] = sum(f.endswith(".bin") for f in files)
    with Pool(48) as p:
        res = p.map(check_shard, man, chunksize=1)
        vals = p.map(val_docs, sorted(f"{OUT}/val/{f}" for f in os.listdir(f"{OUT}/val")))
    train_h, shas, total = set(), [], 0
    dup_train = 0
    for sid, err, hs, sha, mx, med in res:
        if err: rep["errors"][sid] = err
        n0 = len(train_h); train_h.update(hs); dup_train += len(hs) - (len(train_h) - n0)
        shas.append(sha)
    shas = np.concatenate(shas)
    rep["train_tokens"] = sum(m["tokens"] for m in man)
    rep["train_docs"] = sum(m["docs"] for m in man)
    rep["dedup_keys"] = int(shas.size)
    rep["dedup_sha_duplicates"] = int(shas.size - np.unique(shas).size)
    rep["train_exact_token_dup_docs"] = dup_train
    rep["max_doc_tokens"] = max(r[4] for r in res)
    v = {}
    for name, ntok, eot0, hs in vals:
        v[name] = dict(tokens=ntok, state_tokens=state["val_tokens"].get(name), docs=len(hs), unique=len(set(hs)),
                       eot_first=bool(eot0), overlap_with_train=sum(h in train_h for h in set(hs)))
    rep["val"] = v
    rep["val_tokens_total"] = sum(x["tokens"] for x in v.values())
    rep["val_overlap_total"] = sum(x["overlap_with_train"] for x in v.values())
    rep["val_internal_dups"] = sum(x["docs"] - x["unique"] for x in v.values())
    rep["val_state_mismatch"] = {k: (x["tokens"], x["state_tokens"]) for k, x in v.items() if x["tokens"] != x["state_tokens"]}
    rep["synthetic_share"] = sorted({m["synthetic_share"] for m in man})
    json.dump(rep, open(f"{OUT}/integrity_report.json", "w"), indent=1)
    print(json.dumps({k: rep[k] for k in rep if k != "val"}, indent=1))
