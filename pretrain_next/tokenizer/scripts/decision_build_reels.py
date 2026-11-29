"""DECISION (b): turn cache/lm/<name>/train.u32 (same 394 MB of text for every tokenizer) into a one-domain uint32 reel for
the epic15a19 C-proxy trainer. The trainer's EOT is id 0, so the tokenizer's separator and id 0 are swapped (a pure
relabelling; held-out ids get the same swap in decision_eval.py). usage: decision_build_reels.py NAME"""
import json, os, sys, numpy as np
R = '/opt/pretrain_next/tokenizer'; n = sys.argv[1]
meta = json.load(open(f'{R}/cache/lm/{n}/meta.json')); sep = meta['sep']
a = np.fromfile(f'{R}/cache/lm/{n}/train.u32', dtype=np.uint32)
if sep:
    z, s = a == 0, a == sep; a[z] = sep; a[s] = 0
assert a[0] == 0
a = np.concatenate([a, np.zeros(1, np.uint32)])
os.makedirs(f'{R}/decision/reels/{n}/lm', exist_ok=True)
a.tofile(f'{R}/decision/reels/{n}/lm/part.u32')
print(n, 'tokens', a.size, 'docs', int((a == 0).sum()), 'max', int(a.max()))
