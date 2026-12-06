"""qform_rows.py (eval pod, 2026-12-06): pack qform docs.jsonl into proxy rows (tok17, [EOT]+tokens, rows of 4097) -> OUT/rows.u16.
Usage: qform_rows.py IN_DIR OUT_DIR [EXCLUDE_SRC_COMMA]   (EXCLUDE: drop docs containing any of these sources, for the held-out-families arm)"""
import json, os, sys, random, collections, numpy as np
from tokenizers import Tokenizer
IN, OUT = sys.argv[1], sys.argv[2]; EXC = set(filter(None, (sys.argv[3] if len(sys.argv) > 3 else "").split(",")))
os.makedirs(OUT, exist_ok=True); SEQ, EOT = 4097, 0
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
docs = [json.loads(l) for l in open(f"{IN}/docs.jsonl")]
docs = [d for d in docs if not (set(d["src"].split("+")) & EXC)]
random.Random(11).shuffle(docs)
stream, by = [], collections.Counter()
for b in range(0, len(docs), 2000):
    for d, e in zip(docs[b:b + 2000], tok.encode_batch([d["text"] for d in docs[b:b + 2000]], add_special_tokens=False)):
        stream += [EOT] + e.ids; by[d["src"]] += len(e.ids) + 1
n = len(stream) // SEQ; np.array(stream[:n * SEQ], dtype=np.uint16).reshape(n, SEQ).tofile(f"{OUT}/rows.u16")
json.dump(dict(docs=len(docs), tokens=len(stream), rows=n, exclude=sorted(EXC), tok_by_src=dict(by.most_common())), open(f"{OUT}/CARD.json", "w"), indent=1)
print("QFORM_ROWS_DONE rows", n, "tokens", len(stream), flush=True)
