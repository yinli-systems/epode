#!/usr/bin/env python3
"""Multi-layer variant lists (phase 2b), built from the phase-1 diagnosis and the single-layer ablations:
  angblk_n{n}      : the contiguous block of n layers with the smallest angular distance d(x_l, x_{l+n}) (Gromov et al.; all-token mean)
  angblkL_n{n}     : the same with the last-token angular distance (their exact protocol), when it picks a different block
  bi_k{k}          : the k layers with the lowest whole-layer BI (ShortGPT)
  single_k{k}      : the k layers whose single removal hurt BPB least (ablation-informed, interactions ignored)
  greedy_k{k}      : the greedy sequence of greedy_drop.py (BPB on a disjoint document set)
  zattn_*          : attention-only removal of the k layers with the lowest attention BI / smallest single-ablation damage
  zshared_*        : all shared experts of the k least important MoE layers
  experts_e{E}     : expert pruning at matched parameter savings: the least-loaded experts of every MoE layer masked
                     (routing mask, no training; loads = diag_layers held-out loads); 88 experts ~ 2 MoE layers
usage: make_variants_multi.py   (writes variants/multi_*.json)"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, '..', 'results'); D = os.path.join(H, 'variants')
S = json.load(open(f'{RES}/diag_x24q_summary.json'))
rows = [json.loads(l) for l in open(f'{RES}/ablate_single.jsonl')]
by = {r['name']: r for r in rows}
base = by['x24q']['bpb_mean7']
dmg = lambda n: by[n]['bpb_mean7'] - base if n in by else np.inf
L = 24
V = []
import csv
ang = {int(r['n']): [float(x) if x else np.nan for x in list(r.values())[1:]] for r in csv.DictReader(open(f'{RES}/diag_x24q_angular_blocks.csv'))}
for n in range(2, 7):
    a = np.array(ang[n]); l = int(np.nanargmin(a))
    V.append(dict(name=f'angblk_n{n}', spec=dict(drop=list(range(l, l + n)))))
    bl = S['best_block_by_angular'][str(n)]['start_last']
    if bl != l:
        V.append(dict(name=f'angblkL_n{n}', spec=dict(drop=list(range(bl, bl + n)))))
bi = np.array(S['BI_layer']); order_bi = [int(i) for i in np.argsort(bi)]
single = sorted(range(L), key=lambda l: dmg(f'drop_L{l:02d}'))
for k in (2, 3, 4, 6, 8):
    V.append(dict(name=f'bi_k{k}', spec=dict(drop=sorted(order_bi[:k]))))
    V.append(dict(name=f'single_k{k}', spec=dict(drop=sorted(single[:k]))))
gp = f'{RES}/greedy_layer.json'
if os.path.exists(gp):
    hist = json.load(open(gp))['history']
    for h in hist[1:]:
        k = len(h['removed'])
        if k in (1, 2, 3, 4, 5, 6, 8):
            V.append(dict(name=f'greedy_k{k}', spec=dict(drop=sorted(h['removed']))))
sa = sorted(range(L), key=lambda l: dmg(f'zattn_L{l:02d}'))
for k in (2, 4, 6, 8, 12):
    V.append(dict(name=f'zattn_k{k}', spec=dict(zero_attn=sorted(sa[:k]))))
ga = f'{RES}/greedy_attn.json'
if os.path.exists(ga):
    for h in json.load(open(ga))['history'][1:]:
        if len(h['removed']) in (4, 6, 8, 12):
            V.append(dict(name=f'greedyattn_k{len(h["removed"])}', spec=dict(zero_attn=sorted(h['removed']))))
ss = sorted(range(2, L), key=lambda l: dmg(f'zshared_L{l:02d}'))
for k in (4, 8):
    V.append(dict(name=f'zshared_k{k}', spec=dict(zero_shared=sorted(ss[:k]))))
# expert pruning at matched savings (least-loaded experts, held-out loads from the diagnosis)
import torch
R = torch.load(f'{RES}/diag_x24q.pt', weights_only=False)
load = sum(R['acc'][d]['load'] for d in R['acc']).numpy(); moe = R['cfg']['moe_layers']
for per in (2, 4, 8):           # experts removed per MoE layer: 44, 88, 176 experts ~ 1, 2, 4 MoE layers of parameters
    pr = {str(l): [int(e) for e in np.argsort(load[j])[:per]] for j, l in enumerate(moe)}
    V.append(dict(name=f'experts_minus{per}', spec=dict(prune_experts=pr)))
os.makedirs(D, exist_ok=True)
for i in range(0, len(V), 11):
    json.dump(V[i:i + 11], open(f'{D}/multi_{i // 11:02d}.json', 'w'), indent=0)
print(len(V), 'variants'); print(json.dumps([(v['name'], v['spec'].get('drop', v['spec'].get('zero_attn', v['spec'].get('zero_shared')))) for v in V]))
