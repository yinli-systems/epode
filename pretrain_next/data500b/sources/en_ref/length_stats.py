"""length_stats.py SOURCE... -- docs/chars/estimated tokens per norm source plus the share at >=30k and >=60k chars (raw material for 8k/16k long-context stages)."""
import sys, glob, json, os
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib")
from normlib import read_shard
out = {}
for src in sys.argv[1:]:
    docs = chars = d30 = c30 = d60 = c60 = 0
    for f in sorted(glob.glob(f"/opt/pretrain_next/data500b/norm/en_ref/{src}/part-*.jsonl.zst")):
        for r in read_shard(f):
            n = len(r["text"]); docs += 1; chars += n
            if n >= 30000: d30 += 1; c30 += n
            if n >= 60000: d60 += 1; c60 += n
    out[src] = dict(docs=docs, chars=chars, tokens_est_B=round(chars / 4.2 / 1e9, 3), docs_ge30k=d30, tokens_ge30k_B=round(c30 / 4.2 / 1e9, 3), docs_ge60k=d60, tokens_ge60k_B=round(c60 / 4.2 / 1e9, 3))
    print(src, out[src], flush=True)
json.dump(out, open("/opt/pretrain_next/data500b/audit/en_ref/length_stats_%s.json" % "_".join(sys.argv[1:3]), "w"), indent=1)
