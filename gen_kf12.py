#!/usr/bin/env python3
"""Greedy continuations from a checkpoint, to read with human eyes. usage: gen_kf12.py <ckpt> <cfg> <tokenizer>"""
import sys
import keyframe_train_take5_v4 as K
import kf12_model as KF
import keyframe_extreme_backend as backend
from eval_kf12 import generate, load

PROMPTS = ['The capital of France is', 'Photosynthesis is the process by which', 'Once upon a time', 'Question: What is 12 * 7?\nAnswer:',
           'def fibonacci(n):\n', 'import numpy as np\n\ndef softmax(x):\n', '中国的首都是', '水的化学式是']
ckpt, cfg, tokenizer = sys.argv[1:4]
backend.configure_performance(True); backend.enable_fa4()
tok = KF.load_tokenizer(tokenizer)
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
model, c = load(ckpt, cfg)
with K.Shadow(model).on():
    outs = generate(model, c, enc, [[K.EOT] + enc(p) for p in PROMPTS], 96, '\u0000', decode)
for p, o in zip(PROMPTS, outs):
    print('GEN', repr(p), '=>', repr(o), flush=True)
