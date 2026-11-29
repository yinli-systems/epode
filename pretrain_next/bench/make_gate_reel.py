#!/usr/bin/env python3
"""Non-repeating reel for the matched-loss precision gate (CPU only, run with taskset -c 64-255).
The speed reels (make_bench_reels.py) repeat 8.7M held-out tokens 20x, which a >=300-step loss comparison would memorise.
This writes ~MAX_TOK tokens of fresh text (prompt + response of the v12 SFT-source files math.jsonl / coder.jsonl, read only)
as one EOT-separated part, same format as make_bench_reels.py.  usage: make_gate_reel.py OUT MAX_TOK SRC.jsonl [SRC.jsonl ...]"""
import json, os, sys
import numpy as np
from tokenizers import Tokenizer
out, max_tok, srcs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
os.makedirs(out, exist_ok=True); f = open(f'{out}/part0000.u16.tmp', 'wb'); n = 0; docs = 0
per = max_tok // len(srcs)
for src in srcs:
    got = 0; buf = []
    def flush():
        global n, docs, got
        for e in tok.encode_batch(buf, add_special_tokens=False):
            a = np.asarray([0] + e.ids, dtype=np.uint16); a.tofile(f); n += len(a); got += len(a); docs += 1
    for l in open(src):
        d = json.loads(l); t = (d.get('prompt') or '') + '\n\n' + (d.get('response') or d.get('text') or '')
        buf.append(t)
        if len(buf) == 4096:
            flush(); buf = []
            if got >= per: break
    if buf and got < per: flush()
np.zeros(1, np.uint16).tofile(f); f.close(); os.replace(f'{out}/part0000.u16.tmp', f'{out}/part0000.u16')
print(json.dumps(dict(tokens=n + 1, docs=docs, srcs=srcs)))
