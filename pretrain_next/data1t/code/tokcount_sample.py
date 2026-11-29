"""Tokenizer-independent token estimates: for each 'name|glob' line on stdin, sample <= N docs (first files), measure bytes/token
for the 4 candidate tokenizers, and scale to the source's full text bytes (sum of 'text' bytes read from all files is too slow,
so total bytes come from FILTER_MANIFEST.json / .done if present, else the sampled ratio x compressed size). Output JSON to argv[2]."""
import sys, glob, json, io, os
import zstandard as zstd
from tokenizers import Tokenizer
TK = {"tok17_65k": "/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json",
      "tok17x_128k": "/opt/pretrain_next/tokenizer/trained/tok17x_128k_r3.json",
      "qwen3_151k": "/opt/pretrain_next/tokenizer/toks/Qwen__Qwen3-8B/tokenizer.json",
      "qwen38_248k": "/opt/pretrain_next/tokenizer/toks/Qwen__Qwen3.8-Flash-Next-FP8/tokenizer.json"}
N = int(sys.argv[1]); tks = {k: Tokenizer.from_file(v) for k, v in TK.items()}
res = {}
for line in sys.stdin:
    if not line.strip(): continue
    name, pat = line.strip().split("|"); files = sorted(glob.glob(pat)); texts = []; comp = sum(os.path.getsize(f) for f in files)
    for f in files[:3]:
        for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
            texts.append(json.loads(l)["text"])
            if len(texts) >= N: break
        if len(texts) >= N: break
    sb = sum(len(t.encode()) for t in texts); sc = sum(os.path.getsize(f) for f in files[:3])
    r = {"files": len(files), "compressed_bytes": comp, "sample_docs": len(texts), "sample_bytes": sb}
    # estimate total uncompressed bytes from the compression ratio of the sampled files (approximate: partial last file)
    for k, t in tks.items():
        n = sum(len(e.ids) for e in t.encode_batch(texts, add_special_tokens=False)); r[f"bytes_per_token_{k}"] = round(sb / max(1, n), 4)
    res[name] = r; print(name, r, flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
