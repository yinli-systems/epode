#!/usr/bin/env python3
"""math_proxy_rows.py (FLAGSHIP; main 12-06 20:15 Dubai): pack the math batch docs into proxy rows exactly like data_hunt qform_rows.py
(tok17 bpe65536_r1, [EOT]+tokens, shuffled seed 11, rows of 4097) -> /opt/tmp/MATHB/rows.u16 + CARD.json, then copied to the eval pod
(/opt/flag_eval/data_hunt/MATHB) for proxy arm MATHB (5%)."""
import io, json, os, random, collections, numpy as np, zstandard
from tokenizers import Tokenizer
SRC = ["omi2_gsm", "omi2_mathorig", "metamath_gsm", "ape_zh", "arith_en", "arith_zh"]; OUT = "/opt/tmp/MATHB2"; os.makedirs(OUT, exist_ok=True)
tok = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); SEQ, EOT = 4097, 0
docs = []
for s in SRC:
    with open(f"/opt/fd1t/staging/math_raw/{s}.jsonl.zst", "rb") as f:
        docs += [json.loads(l) for l in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8")]
random.Random(11).shuffle(docs); stream, by = [], collections.Counter()
for b in range(0, len(docs), 4000):
    for d, e in zip(docs[b:b + 4000], tok.encode_batch([d["text"] for d in docs[b:b + 4000]], add_special_tokens=False)):
        stream += [EOT] + e.ids; by[d["src"]] += len(e.ids) + 1
n = len(stream) // SEQ; np.array(stream[:n * SEQ], dtype=np.uint16).reshape(n, SEQ).tofile(f"{OUT}/rows.u16.part")
json.dump(dict(docs=len(docs), tokens=len(stream), rows=n, tok_by_src=dict(by.most_common())), open(f"{OUT}/CARD.json.part", "w"), indent=1)
os.replace(f"{OUT}/rows.u16.part", f"{OUT}/rows.u16"); os.replace(f"{OUT}/CARD.json.part", f"{OUT}/CARD.json")
print("MATHB_ROWS_DONE rows", n, "tokens", len(stream), dict(by.most_common()), flush=True)
