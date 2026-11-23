"""piqa_cut: closes the PIQA gap in the Keyframe contamination index and scans a finished reel build for PIQA overlap.

Read-only on the reel: writes <reel>/piqa_cut.json (hits + a doc drop list the loader can mask) and a new index file
benchmark_ngrams_r3.pkl (r2 + PIQA) for future builds. Same normalization, 13-grams and contiguous-run rule as darkroom.
  PYTHONHASHSEED=0 python piqa_cut.py <reel_dir> <index_r2.pkl>
"""
import os, sys, json, pickle, collections
from multiprocessing import Pool
assert os.environ.get("PYTHONHASHSEED") == "0"
import numpy as np, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_lens.py")).read().split("# (name, repo, config, splits)")[0]
exec(src)  # tokens(), ngrams(), informative(), N
REEL, IDX = sys.argv[1], sys.argv[2]
NEED_EN, NEED_ZH = 8, 18
G = {}


def piqa_grams():
    grams, items, files = set(), 0, []
    for split in ("validation", "test"):
        f = f"plain_text/{split}/0000.parquet"
        t = pq.read_table(hf_hub_download("ybisk/piqa", f, repo_type="dataset", revision="refs/convert/parquet")).to_pylist()
        files.append(f"ybisk/piqa@refs/convert/parquet:{f} ({len(t)} rows)")
        for row in t:
            # a leak shows up as the goal followed by one solution, or the whole item
            for s in (f"{row['goal']} {row['sol1']}", f"{row['goal']} {row['sol2']}", f"{row['goal']} {row['sol1']} {row['sol2']}"):
                tk = tokens(s)
                if len(tk) >= N:
                    grams |= ngrams(tk)
            items += 1
    return grams, items, files


def init(grams):
    import tiktoken
    G["enc"], G["g"] = tiktoken.get_encoding("cl100k_base"), grams


def scan(text):
    tk = tokens(text)
    run = best = at = 0
    for i in range(len(tk) - N + 1):
        if hash(" ".join(tk[i:i + N])) in G["g"]:
            run += 1
            if run > best:
                best, at = run, i
        else:
            run = 0
    return best, " ".join(tk[max(0, at - best + 1): at + N])[:300] if best else ""


def doc_texts(arr, offs, lens):
    enc = G["enc"]
    for j, (o, l) in enumerate(zip(offs, lens)):
        yield j, enc.decode(arr[o + 1:o + l].tolist())


def run_job(job):
    kind, path = job
    arr = np.fromfile(path, dtype=np.uint32)
    if kind == "train":
        z = np.load(path[:-4] + ".idx.npz")
        offs, lens, srcs = z["offset"].astype(np.int64), z["length"].astype(np.int64), z["source"]
    else:
        offs = np.nonzero(arr == 100257)[0]; lens = np.diff(np.append(offs, arr.size)); srcs = None
    hits, minor = [], 0
    for j, text in doc_texts(arr, offs, lens):
        best, snip = scan(text)
        if not best:
            continue
        cjk = len(CJK.findall(text)) / max(1, len(text))
        if best >= (NEED_ZH if cjk > 0.2 else NEED_EN):
            hits.append(dict(doc=j, run=best, tokens=int(lens[j]), source=int(srcs[j]) if srcs is not None else None, snip=snip))
        else:
            minor += 1
    return kind, os.path.basename(path), len(offs), hits, minor


import re
CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")

if __name__ == "__main__":
    grams, items, files = piqa_grams()
    index = pickle.load(open(IDX, "rb")); meta = json.load(open(IDX.replace(".pkl", ".json")))
    new = sum(1 for g in grams if g not in index)
    for g in grams:
        index.setdefault(g, "piqa")
    meta["benchmarks"]["piqa"] = dict(repo="ybisk/piqa", revision="refs/convert/parquet", items=items, ngrams=len(grams), added=new, files=files, errors=[])
    meta["total_ngrams"] = len(index)
    r3 = os.path.join(os.path.dirname(IDX), "benchmark_ngrams_r3.pkl")
    pickle.dump(index, open(r3 + ".tmp", "wb")); os.rename(r3 + ".tmp", r3)
    json.dump(meta, open(r3.replace(".pkl", ".json"), "w"), indent=1)
    print(f"piqa: {items} items, {len(grams)} ngrams ({new} new) -> {r3} total {len(index)}", flush=True)
    jobs = [("train", f"{REEL}/shards/{f}") for f in sorted(os.listdir(f"{REEL}/shards")) if f.endswith(".bin")]
    jobs += [("val", f"{REEL}/val/{f}") for f in sorted(os.listdir(f"{REEL}/val"))]
    man = {json.loads(l)["file"]: json.loads(l) for l in open(f"{REEL}/manifest.jsonl")}
    inv = {v: k for k, v in next(iter(man.values()))["source_ids"].items()}
    rep = dict(benchmark="piqa", items=items, rule=f">= {NEED_EN} consecutive 13-gram windows (>= 20 words), {NEED_ZH} for CJK",
               scanned_docs=0, minor_docs=0, train_hits=[], val_hits=[])
    with Pool(120, initializer=init, initargs=(grams,)) as p:
        for k, (kind, f, n, hits, minor) in enumerate(p.imap_unordered(run_job, jobs)):
            rep["scanned_docs"] += n; rep["minor_docs"] += minor
            for h in hits:
                h["file"] = f
                if h["source"] is not None:
                    h["source"] = inv[h["source"]]
            rep[f"{kind}_hits"] += hits
            if k % 10 == 0:
                print(f"{k+1}/{len(jobs)} scanned, train hits {len(rep['train_hits'])}, val hits {len(rep['val_hits'])}", flush=True)
    rep["train_hit_tokens"] = sum(h["tokens"] for h in rep["train_hits"])
    rep["hits_by_source"] = dict(collections.Counter(h["source"] for h in rep["train_hits"]))
    rep["drop_list"] = sorted([h["file"], h["doc"]] for h in rep["train_hits"])
    json.dump(rep, open(f"{REEL}/piqa_cut.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("train_hits", "val_hits", "drop_list")}, indent=1), flush=True)
