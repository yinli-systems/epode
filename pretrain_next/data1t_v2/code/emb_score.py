#!/usr/bin/env python3
"""emb_score.py - batch quality scoring with the embedding classifier (multilingual-e5 mean-pool + MLP head from emb_clf.py fit).
  emb_score.py --root /opt/fd1t --head emb/head_e5s256.pkl --model intfloat/multilingual-e5-small --max-len 256 --gpu 0 --ngpu 2 [--limit N]
For every decon/text/<g>/<s>/part-*.jsonl.zst (.cdone) writes qs_emb/<g>__<s>__<shard>.eqs.npy (float16, one score per doc, A..D = 3..0 scale).
GPU i takes shards with hash % ngpu == i. bf16, length-bucketed batches (sorted by char length inside a shard), tokenisation in a
background thread so the GPU is not starved. Resumable (skips existing outputs). Prints docs/s.
"""
import argparse, itertools, glob, io, json, os, pickle, queue, threading, time, zlib
import numpy as np

KEYS = ["en", "zh", "math", "code"]


def key_of(g):
    return 3 if g == "code" else 2 if g == "math" else 1 if g == "zh" else 0


def view(t):
    return t[:1500] + ("\n" + t[-400:] if len(t) > 1900 else "")


TOK = None; MAXLEN = 512; PAUSE = "/dev/shm/pause_emb_gpu"


def parse_view(l):
    return view(json.loads(l)["text"])


def tok_batch(a):
    idx, tx = a
    b = TOK(["passage: " + t for t in tx], truncation=True, max_length=MAXLEN, padding=True, return_tensors="np")
    return idx, {k: v for k, v in b.items() if k in ("input_ids", "attention_mask")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="/opt/fd1t"); ap.add_argument("--head", required=True)
    ap.add_argument("--model", default="intfloat/multilingual-e5-small"); ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--ngpu", type=int, default=1); ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--in-dir", default="decon/text"); ap.add_argument("--out-dir", default="qs_emb"); ap.add_argument("--sources", default="")
    a = ap.parse_args(); want = set(a.sources.split(",")) if a.sources else None
    import multiprocessing as mp
    global TOK, MAXLEN
    from transformers import AutoTokenizer as _AT
    TOK = _AT.from_pretrained(a.model); MAXLEN = a.max_len
    pool = mp.get_context("fork").Pool(a.workers)            # forked before CUDA init: workers read + parse + tokenize
    import torch, zstandard as zstd
    from transformers import AutoTokenizer, AutoModel
    torch.cuda.set_device(a.gpu); dev = f"cuda:{a.gpu}"
    enc = AutoModel.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()
    mlp = pickle.load(open(a.head, "rb"))
    W = [torch.tensor(w, dtype=torch.float32, device=dev) for w in mlp.coefs_]; B = [torch.tensor(b, dtype=torch.float32, device=dev) for b in mlp.intercepts_]
    def head(x):
        for i, (w, b) in enumerate(zip(W, B)):
            x = x @ w + b
            if i < len(W) - 1: x = torch.relu(x)
        return x.squeeze(-1)
    os.makedirs(f"{a.root}/{a.out_dir}", exist_ok=True)
    if os.path.exists(PAUSE): print("PAUSE flag present, not starting", flush=True); return
    done_mark = ".cdone" if a.in_dir == "decon/text" else ""     # norm shards are final when they exist (writer renames from .tmp)
    shards = [p for p in sorted(glob.glob(f"{a.root}/{a.in_dir}/*/*/part-*.jsonl.zst")) if (not done_mark or os.path.exists(p + done_mark))
              and zlib.crc32(p.encode()) % a.ngpu == a.gpu and (want is None or p.split("/")[-2] in want)]
    if want is not None:                                   # interleave sources (round-robin in --sources order) so every source gets scored early
        order = a.sources.split(","); by = {x: [p for p in shards if p.split("/")[-2] == x] for x in order}
        shards = [q for grp in itertools.zip_longest(*[by[x] for x in order]) for q in grp if q]
    if a.limit: shards = shards[:a.limit]
    tot = 0; t0 = time.time()
    for p in shards:
        g, s = p.split("/")[-3:-1]; out = f"{a.root}/{a.out_dir}/{g}__{s}__{os.path.basename(p)}.eqs.npy"
        if os.path.exists(out): continue
        lines = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8").readlines()
        texts = pool.map(parse_view, lines, chunksize=2000); del lines
        order = np.argsort([len(t) for t in texts]); scores = np.zeros(len(texts), np.float32); k = key_of(g)
        batches = [(order[i:i + a.bs], [texts[j] for j in order[i:i + a.bs]]) for i in range(0, len(order), a.bs)]
        with torch.no_grad():
            paused = False
            for idx, enc_np in pool.imap(tok_batch, batches):
                if os.path.exists(PAUSE):                        # trainer priority: drop this shard (no output) and exit within ~1 batch
                    paused = True; break
                b = {kk: torch.from_numpy(v).to(dev, non_blocking=True) for kk, v in enc_np.items()}
                h = enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
                e = torch.nn.functional.normalize(((h * m).sum(1) / m.sum(1)).float(), dim=-1)
                oh = torch.zeros(len(idx), 4, device=dev); oh[:, k] = 1
                scores[idx] = head(torch.cat([e, oh], 1)).cpu().numpy()
        if paused:
            pool.terminate(); print(time.strftime("%H:%M:%S"), f"gpu{a.gpu}", "PAUSED (flag)", PAUSE, flush=True); return
        np.save(out + ".tmp.npy", scores.astype(np.float16)); os.replace(out + ".tmp.npy", out)
        tot += len(texts); print(time.strftime("%H:%M:%S"), f"gpu{a.gpu}", os.path.basename(out), len(texts), f"{tot / (time.time() - t0):.0f} docs/s", flush=True)
    print("EMB_SCORE_DONE", f"gpu{a.gpu}", tot, flush=True)


if __name__ == "__main__":
    main()
