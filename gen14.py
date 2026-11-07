#!/usr/bin/env python3
"""Greedy replies from one or more checkpoints to the same prompts, to read with human eyes.
usage: gen14.py <prompts.json> <max_new> <ckpt> [<ckpt> ...]; prompts.json is a list of {"p": prompt, "stop": stop string}."""
import json, sys
import keyframe_train_take5_v4 as K
import kf12_model as KF
import keyframe_extreme_backend as backend
from eval_kf12 import generate, load

R = '/opt/keyframe-v12-20261106'
prompts, max_new = json.load(open(sys.argv[1])), int(sys.argv[2])
backend.configure_performance(True); backend.enable_fa4()
tok = KF.load_tokenizer(f'{R}/tok/bpe49152.json')
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
for ck in sys.argv[3:]:
    model, c = load(ck, f'{R}/kf13_cfg.json')
    with K.Shadow(model).on():
        outs = {}
        for stop in sorted({p['stop'] for p in prompts}):
            group = [p for p in prompts if p['stop'] == stop]
            for p, o in zip(group, generate(model, c, enc, [[K.EOT] + enc(p['p']) for p in group], max_new, stop, decode)):
                outs[p['p']] = o
    for p in prompts:
        print(json.dumps(dict(ckpt=ck, prompt=p['p'], reply=outs[p['p']]), ensure_ascii=False), flush=True)
    del model
