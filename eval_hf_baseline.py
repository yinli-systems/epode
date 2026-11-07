#!/usr/bin/env python3
"""Score a public Hugging Face model on the same multiple-choice items and rules as eval_kf12.py, so results compare directly.

usage: eval_hf_baseline.py <model> <out.json> [per_task]
"""
import collections, json, os, random, sys, time
import torch

EVAL = '/opt/omni-tide-20261102/data/keyframe_evalset_v4.json'
AVG8 = ('hellaswag', 'arc_easy', 'arc_challenge', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq')
name, out = sys.argv[1:3]
per_task = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
items = json.load(open(EVAL)); rng = random.Random(7); by = collections.defaultdict(list)
for it in items:
    by[it['task']].append(it)
chosen = [it for t, v in sorted(by.items()) for it in rng.sample(v, min(per_task, len(v)))]
enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
segs = []
for ii, it in enumerate(chosen):
    for ci, (ctx, cont) in enumerate(it['choices']):
        a, b = enc(ctx), enc(cont)
        a = a[-(1000 - len(b)):]
        segs.append((ii, ci, [bos] + a + b, 1 + len(a), max(1, len(cont))))
order = sorted(range(len(segs)), key=lambda i: len(segs[i][2]))
score = collections.defaultdict(dict); t0 = time.time(); i = 0
with torch.inference_mode():
    while i < len(order):
        L = len(segs[order[min(i + 255, len(order) - 1)]][2]); n = max(1, min(256, 12288 // L)); part = order[i:i + n]; i += n   # logits are the memory cost, and this shares a GPU with training
        L = max(len(segs[j][2]) for j in part)
        x = torch.full((len(part), L), tok.pad_token_id or 0, dtype=torch.long, device='cuda'); m = torch.zeros_like(x)
        for r, j in enumerate(part):
            ids = segs[j][2]; x[r, :len(ids)] = torch.tensor(ids, device='cuda'); m[r, :len(ids)] = 1
        lp = torch.log_softmax(model(input_ids=x, attention_mask=m).logits.float(), -1)
        for r, j in enumerate(part):
            ii, ci, ids, start, chars = segs[j]
            t = torch.tensor(ids[start:], device='cuda')
            score[ii][ci] = (float(lp[r, start - 1:len(ids) - 1].gather(1, t[:, None]).sum()), chars)
acc = collections.defaultdict(list)
for ii, it in enumerate(chosen):
    ch = score[ii]; key = (lambda j: ch[j][0] / ch[j][1]) if it.get('norm') else (lambda j: ch[j][0])
    acc[it['task']].append(float(max(range(len(it['choices'])), key=key) == it['gold']))
res = {t: round(100 * sum(v) / len(v), 2) for t, v in acc.items()}
res['avg8'] = round(sum(res[t] for t in AVG8) / 8, 2)
json.dump(dict(model=name, mc=res, seconds=round(time.time() - t0)), open(out, 'w'), indent=1)
print('HF_EVAL', name, json.dumps(res), round(time.time() - t0), flush=True)
