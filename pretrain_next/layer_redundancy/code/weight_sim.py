#!/usr/bin/env python3
"""Weight-space similarity between x24q's layers (is weight averaging of two layers even meaningful?).

For every pair of layers (l, m):
  attention: cosine of the flattened wqg / wkv / wo; and after the best one-to-one matching of query heads (16) within the pair
  MoE: experts of m matched to experts of l (Hungarian on the cosine of flattened [w13; w2^T]); mean matched cosine, and the
       same after also aligning each matched pair's 1024 hidden units (Hungarian on gate-row cosine): the upper bound of
       "these two experts are the same function up to a permutation"
  shared expert / dense MLP: cosine before / after hidden-unit alignment
  norms: cosine of n1 / n2 gains; value-residual lambda per layer
Reference: two random Gaussian matrices of this size have cosine ~0 (+- 1e-3).
usage: weight_sim.py --out ../results/weight_sim.json"""
import argparse, json, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as C, lr_merge as LM

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--hidden-pairs', default='adjacent')
a = ap.parse_args(); t0 = time.time()
torch.set_grad_enabled(False)
m = C.build_x24q(); B = list(m.blocks); L = len(B)
cos = lambda x, y: float(F.cosine_similarity(x.flatten().float(), y.flatten().float(), dim=0))
res = dict(attn={k: np.zeros((L, L)).tolist() for k in ('wqg', 'wkv', 'wo')}, n1=np.zeros((L, L)).tolist(), n2=np.zeros((L, L)).tolist(),
           lam=[float(b.attn.lam) if b.attn.lam is not None else None for b in B], expert_match={}, shared={}, norms={})
for i in range(L):
    for j in range(L):
        for k in ('wqg', 'wkv', 'wo'):
            res['attn'][k][i][j] = cos(getattr(B[i].attn, k).weight, getattr(B[j].attn, k).weight)
        res['n1'][i][j] = cos(B[i].n1.weight, B[j].n1.weight); res['n2'][i][j] = cos(B[i].n2.weight, B[j].n2.weight)
res['norms'] = {i: dict(n1_mean=float(B[i].n1.weight.float().mean()), n2_mean=float(B[i].n2.weight.float().mean()),
                        wo_rms=float(B[i].attn.wo.weight.float().pow(2).mean().sqrt())) for i in range(L)}
moe = [i for i in range(L) if B[i].is_moe]
pairs = [(moe[k], moe[k + 1]) for k in range(len(moe) - 1)] + [(moe[0], moe[-1]), (2, 12), (12, 13)]
for (l, n) in pairs:
    w0 = torch.cat([B[l].ffn.w13.flatten(1), B[l].ffn.w2.transpose(1, 2).flatten(1)], 1).float()
    w1 = torch.cat([B[n].ffn.w13.flatten(1), B[n].ffn.w2.transpose(1, 2).flatten(1)], 1).float()
    S = (F.normalize(w0, dim=1) @ F.normalize(w1, dim=1).T).cpu().numpy()
    p = LM._hung(S)
    within = (F.normalize(w0, dim=1) @ F.normalize(w0, dim=1).T).cpu().numpy(); np.fill_diagonal(within, np.nan)
    after = []
    for e in range(0, 44, 4):                                   # hidden-unit alignment on 11 matched pairs (cost: Hungarian 1024^2)
        hp = LM.hidden_perm(B[l].ffn.w13[e], B[n].ffn.w13[p[e]])
        w13b, w2b = LM._perm_mlp(B[n].ffn.w13[p[e]], B[n].ffn.w2[p[e]], hp)
        after.append(dict(w13=cos(B[l].ffn.w13[e], w13b), w2=cos(B[l].ffn.w2[e], w2b)))
    res['expert_match'][f'{l}-{n}'] = dict(matched_cos_mean=float(S[np.arange(44), p].mean()), matched_cos_max=float(S[np.arange(44), p].max()),
                                           unmatched_cos_abs_mean=float(np.abs(S).mean()), within_layer_abs_mean=float(np.nanmean(np.abs(within))),
                                           hidden_aligned_w13_mean=float(np.mean([x['w13'] for x in after])), hidden_aligned_w2_mean=float(np.mean([x['w2'] for x in after])))
    hp = LM.hidden_perm(B[l].ffn.shared.w13.weight, B[n].ffn.shared.w13.weight)
    w13b, w2b = LM._perm_mlp(B[n].ffn.shared.w13.weight, B[n].ffn.shared.w2.weight, hp)
    res['shared'][f'{l}-{n}'] = dict(raw_w13=cos(B[l].ffn.shared.w13.weight, B[n].ffn.shared.w13.weight), aligned_w13=cos(B[l].ffn.shared.w13.weight, w13b),
                                     aligned_w2=cos(B[l].ffn.shared.w2.weight, w2b))
    print('WSIM', l, n, json.dumps(res['expert_match'][f'{l}-{n}']), json.dumps(res['shared'][f'{l}-{n}']), f'{time.time() - t0:.0f} s', flush=True)
hp = LM.hidden_perm(B[0].ffn.w13.weight, B[1].ffn.w13.weight)
w13b, w2b = LM._perm_mlp(B[1].ffn.w13.weight, B[1].ffn.w2.weight, hp)
res['dense01'] = dict(raw_w13=cos(B[0].ffn.w13.weight, B[1].ffn.w13.weight), aligned_w13=cos(B[0].ffn.w13.weight, w13b), aligned_w2=cos(B[0].ffn.w2.weight, w2b))
# random control: a Gaussian matrix of the expert size matched to x24q experts
g = torch.randn_like(B[5].ffn.w13[0].float()); hp = LM.hidden_perm(B[5].ffn.w13[0], g.to(B[5].ffn.w13.dtype))
res['random_control_hidden_aligned_w13'] = cos(B[5].ffn.w13[0], LM._perm_mlp(g, torch.zeros(2048, 1024, device='cuda'), hp)[0])
res['seconds'] = round(time.time() - t0)
json.dump(res, open(a.out, 'w'), indent=1)
print('WSIM_DONE', json.dumps(dict(dense01=res['dense01'], random=res['random_control_hidden_aligned_w13'])), flush=True)
