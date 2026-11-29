#!/usr/bin/env python3
"""Step 1a: which Qwen layer matches a Saga MoE layer? Linear CKA between Saga's normalised MoE input (block.n2 output) and
Qwen's normalised MoE input (post_attention_layernorm output) on token-boundary-aligned positions of the same text.

Text: align_docs.jsonl, all groups, both splits, every STRIDE-th aligned position. Also reports the tok17/Qwen boundary
agreement per group (fraction of tok17 token ends that are also Qwen token ends).
out: $W/results/cka_layers.json
"""
import json, sys, time
import torch
import et_common as C

STRIDE = 8
S_LAYERS = list(range(2, 24))
Q_LAYERS = list(range(0, 48))
t0 = time.time()
t17, tq = C.tokenizers()
docs = C.load_docs()
pairs = []
for d in docs:
    p = C.pair_doc(d['text'], t17, tq)
    p['s_pos'], p['q_pos'] = p['s_pos'][::STRIDE], p['q_pos'][::STRIDE]
    p['group'] = d['group']; pairs.append(p)
agree = {g: round(sum(p['agree'] for p in pairs if p['group'] == g) / sum(1 for p in pairs if p['group'] == g), 4) for g in ('en', 'code', 'math', 'zh')}
print('agree', agree, 'positions', sum(len(p['s_pos']) for p in pairs), flush=True)
groups = torch.tensor([['en', 'code', 'math', 'zh'].index(p['group']) for p in pairs for _ in p['s_pos']])

saga, c = C.load_saga()
S = C.saga_states(saga, c, pairs, {f's{i}': (saga.blocks[i].n2, 'out') for i in S_LAYERS})
del saga; torch.cuda.empty_cache()
print('saga done', round(time.time() - t0), flush=True)
qm = C.load_qwen()
print('qwen loaded', round(time.time() - t0), flush=True)
Q = C.qwen_states(qm, pairs, {f'q{l}': (qm.model.layers[l].post_attention_layernorm, 'out') for l in Q_LAYERS}, batch=16)
del qm; torch.cuda.empty_cache()
print('qwen done', round(time.time() - t0), flush=True)


def prep(t, mask=None):
    x = t.cuda().float()
    if mask is not None:
        x = x[mask.cuda()]
    x = x - x.mean(0, keepdim=True)
    return x, (x.T @ x).pow(2).sum().sqrt()


out = dict(stride=STRIDE, positions=int(len(groups)), agree=agree, s_layers=S_LAYERS, q_layers=Q_LAYERS, cka={}, cka_by_group={})
sel = groups < 3                                    # en + code + math
qprep = {l: prep(Q[f'q{l}'], sel) for l in Q_LAYERS}
for i in S_LAYERS:
    x, nx = prep(S[f's{i}'], sel)
    out['cka'][i] = [round(float((x.T @ qprep[l][0]).pow(2).sum() / (nx * qprep[l][1])), 4) for l in Q_LAYERS]
    print(i, 'best q', Q_LAYERS[max(range(len(Q_LAYERS)), key=lambda k: out['cka'][i][k])], max(out['cka'][i]), flush=True)
del qprep
for gi, g in enumerate(('en', 'code', 'math', 'zh')):
    m = groups == gi
    qp = {l: prep(Q[f'q{l}'], m) for l in Q_LAYERS}
    out['cka_by_group'][g] = {}
    for i in (10, 11, 12):
        x, nx = prep(S[f's{i}'], m)
        out['cka_by_group'][g][i] = [round(float((x.T @ qp[l][0]).pow(2).sum() / (nx * qp[l][1])), 4) for l in Q_LAYERS]
    del qp
out['seconds'] = round(time.time() - t0)
json.dump(out, open(C.W + '/results/cka_layers.json', 'w'), indent=1)
print('saved', out['seconds'])
