"""bpt_tok17.py ROOT N: measured tok17 bytes/token per source (first N docs of the first finished shard) -> stdout JSON"""
import sys, glob, json, io, os, itertools
import zstandard as zstd
from tokenizers import Tokenizer
t = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); root, n = sys.argv[1], int(sys.argv[2]); res = {}
for d in sorted(glob.glob(f"{root}/*/*")):
    fs = sorted(f for f in glob.glob(f"{d}/part-*.jsonl.zst") if os.path.exists(f + ".fdone"))
    if not fs: continue
    tx = [json.loads(l)["text"] for l in itertools.islice(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(fs[0], "rb")), encoding="utf-8"), n)]
    b = sum(len(x.encode()) for x in tx); k = sum(len(e.ids) for e in t.encode_batch(tx, add_special_tokens=False))
    res[os.path.basename(d)] = dict(docs=len(tx), bytes=b, tokens=k, bytes_per_token=round(b / max(1, k), 3), chars_per_token=round(sum(map(len, tx)) / max(1, k), 3))
print(json.dumps(res, indent=1))
