#!/usr/bin/env python3
"""Greedy multi-layer removal by measured damage (no training): at each step remove the unit whose removal raises held-out BPB
(mean of the 7 text domains, --docs per domain, trainer KF_VAL text protocol) the least, given the units already removed.
Units: --unit layer (whole blocks), attn (attention sub-blocks: wo zeroed) or ffn (FFN/MoE sub-blocks). The selection set is
disjoint from the fast_mc_multi BPB set (documents --skip.. of each file), so the chosen sequence is then scored fairly there.
usage: greedy_drop.py --unit layer --steps 8 --out ../results/greedy_layer.json"""
import argparse, json, math, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as C

ap = argparse.ArgumentParser(); ap.add_argument('--unit', default='layer'); ap.add_argument('--steps', type=int, default=8)
ap.add_argument('--docs', type=int, default=24); ap.add_argument('--skip', type=int, default=200); ap.add_argument('--out', required=True)
ap.add_argument('--protect', default='', help='never remove these layers (comma list)')
a = ap.parse_args(); t0 = time.time()
m = C.build_x24q()
tok = C.tokenizer(); doms = [d for d in C.DOMAINS if d != 'chat_plain']
data = {}
for d in doms:
    texts = [json.loads(l)[:6000] for i, l in zip(range(a.skip + a.docs), open(f'{C.R}/tok/heldout/{d}.jsonl')) if i >= a.skip]
    data[d] = [([0] + tok.encode(t, add_special_tokens=False).ids[:4094], len(t.encode())) for t in texts]


@torch.inference_mode()
def bpb():
    r = {}
    for d, rows in data.items():
        nll = nb = 0.
        for ids, nby in rows:
            x = torch.tensor([ids], device='cuda'); lg = m(input_ids=x).logits[0].float()
            nll += float(F.cross_entropy(lg[:-1], x[0, 1:], reduction='sum')); nb += nby
        r[d] = nll / math.log(2) / nb
    return r


def spec_of(units):
    return {'layer': dict(drop=units), 'attn': dict(zero_attn=units), 'ffn': dict(zero_ffn=units)}[a.unit]


base = bpb(); bm = float(np.mean(list(base.values())))
print('GREEDY base', round(bm, 5), f'{time.time() - t0:.0f} s', flush=True)
protect = {int(x) for x in a.protect.split(',') if x}
chosen, hist = [], [dict(removed=[], bpb=base, mean=bm)]
for st in range(a.steps):
    cands = []
    for l in range(24):
        if l in chosen or l in protect:
            continue
        undo = C.apply_variant(m, spec_of(chosen + [l]))
        try:
            r = bpb()
        finally:
            undo()
        cands.append((float(np.mean(list(r.values()))), l, r))
    cands.sort()
    best = cands[0]; chosen.append(best[1])
    hist.append(dict(removed=list(chosen), bpb=best[2], mean=best[0], runner_up=[(c[1], round(c[0], 5)) for c in cands[1:6]]))
    print('GREEDY step', st + 1, 'remove', best[1], 'mean bpb', round(best[0], 5), '(+%.2f%%)' % (100 * (best[0] / bm - 1)),
          'next best', [(c[1], round(c[0], 4)) for c in cands[1:4]], f'{time.time() - t0:.0f} s', flush=True)
    json.dump(dict(unit=a.unit, docs=a.docs, skip=a.skip, history=hist), open(a.out, 'w'), indent=1)
print('GREEDY_DONE', chosen, flush=True)
