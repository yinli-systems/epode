"""For each model tokenizer: share of UEval items (main variant) where encoding context+choice merges across the boundary, i.e. the
tokens of the context alone are not a prefix of the tokens of context+choice (lm-eval then scores a truncated / empty continuation)."""
import json, glob, os, sys
from transformers import AutoTokenizer, PreTrainedTokenizerFast
items = []
for f in sorted(glob.glob("/opt/flag_eval/ueval_v1/data/*.jsonl")):
    for l in open(f): items.append(json.loads(l))
def check(tok, name):
    bad = empty = n = 0; cells = {}
    for r in items:
        ctx = r["context"]; c_ids = tok.encode(ctx, add_special_tokens=False)
        for ch in r["choices"]:
            w = tok.encode(ctx + ch, add_special_tokens=False); n += 1
            if w[:len(c_ids)] != c_ids:
                bad += 1; k = r["id"].rsplit("-", 1)[0]; cells[k] = cells.get(k, 0) + 1
                if len(w) <= len(c_ids): empty += 1
    print(f"{name:42s} merged {bad}/{n} ({100*bad/n:.2f}%) empty {empty}  cells {dict(sorted(cells.items(), key=lambda x: -x[1])[:5])}", flush=True)
check(PreTrainedTokenizerFast(tokenizer_file="/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json"), "flagship tok17")
for d in sorted(glob.glob("/opt/peer_eval/models/*")):
    try: check(AutoTokenizer.from_pretrained(d, trust_remote_code=True), os.path.basename(d))
    except Exception as e: print(os.path.basename(d), "ERR", str(e)[:100])
