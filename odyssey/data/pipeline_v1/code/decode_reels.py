"""Curated u16 reels (bpe49152 or bpe65536_r1) -> decoded TEXT jsonl.zst (tokenizer-independent). Docs split on EOT=0.
Reads /workspace with at most 4 concurrent copies (semaphore), processes from local stage dir. Resumable (.done)."""
import sys, os, glob, shutil, json, subprocess, numpy as np, zstandard as zstd
from multiprocessing import Pool, Semaphore
from tokenizers import Tokenizer
W = "/workspace/epode_data_curated_20261129"; R = "/opt/pretrain_next/data1t"
DIRS = ["code/reels_bpe49152_opc_anneal", "math/reels_bpe49152_swallow_math_text", "reasoning/reels_bpe49152_gen_reason", "math/reels_bpe65536_math15_sol_f36"]
sem = None
def init(s):
    global sem, old, new
    sem = s; old = {"49152": Tokenizer.from_file(R + "/code/bpe49152.json"), "65536": Tokenizer.from_file(R + "/code/bpe65536_r1.json")}
def job(a):
    d, f = a; name = os.path.basename(f); od = f"{R}/text/curated/{d.replace('/', '__')}"; os.makedirs(od, exist_ok=True)
    out = f"{od}/{name[:-4]}.jsonl.zst"
    if os.path.exists(out + ".done"): return d, 0, 0
    tmp = f"{R}/stage/{name}"
    with sem:
        subprocess.run(["timeout", "600", "cp", f, tmp], check=True)
    a = np.fromfile(tmp, dtype=np.uint16); os.remove(tmp)
    cuts = np.flatnonzero(a == 0); docs = []; s = 0
    for c in cuts:
        if c > s: docs.append(a[s:c].tolist())
        s = c + 1
    if s < len(a): docs.append(a[s:].tolist())  # trailing doc without EOT (shouldn't happen)
    tk = old["65536" if "bpe65536" in d else "49152"]
    texts = tk.decode_batch(docs, skip_special_tokens=False)
    c = zstd.ZstdCompressor(level=6); nb = 0
    with open(out + ".tmp", "wb") as fh, c.stream_writer(fh) as w:
        for i, t in enumerate(texts):
            b = json.dumps(dict(id=f"{d}:{name}:{i}", text=t, source=d, lang="", meta={}), ensure_ascii=False).encode() + b"\n"; nb += len(t.encode()); w.write(b)
    os.rename(out + ".tmp", out)
    json.dump(dict(src=f, docs=len(texts), src_tokens=int(len(a)), text_bytes=nb), open(out + ".done", "w"))
    o = texts
    return d, len(a), len(o)
if __name__ == "__main__":
    os.makedirs(R + "/stage", exist_ok=True)
    jobs = [(d, f) for d in DIRS for f in sorted(glob.glob(f"{W}/{d}/*.u16"))]
    print("files", len(jobs), flush=True)
    with Pool(int(sys.argv[1]), initializer=init, initargs=(Semaphore(4),)) as p:
        for i, (d, o, n) in enumerate(p.imap_unordered(job, jobs)): print(i + 1, d, o, n, flush=True)
    print("DONE", flush=True)
