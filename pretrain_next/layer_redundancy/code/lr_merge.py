"""Layer merging for the ablation scorer (no training).

spec["merge"] = [{"layers": [l0, l1, ...], "how": "avg" | "laco" | "wavg", "w": [...], "match": "none" | "route" | "weight",
                  "align_hidden": bool}]
Each entry replaces the consecutive layers l0..lk by ONE block (it takes l0's place, the others are dropped):
  avg   : theta = mean_i theta_i                          (plain weight averaging)
  wavg  : theta = sum_i w_i theta_i
  laco  : theta = theta_l0 + sum_{i>0} (theta_li - theta_l0)   (LaCo's RDSC merge, Yang et al. 2024)
MoE layers: before averaging, the experts of each later layer are permuted to match l0's experts (Hungarian):
  route : by co-selection counts on held-out text (diag_layers co_k: how often expert e of l0 and f of li pick the same token)
  weight: by cosine of the flattened expert weights (w13 and w2)
  align_hidden: also permute the 1024 hidden units of each matched expert pair (Hungarian on w13 gate-row cosine), and the
          shared expert's / dense MLP's hidden units, so that averaging combines corresponding units (git re-basin style)
Router rows and balancing biases follow the expert permutation. The merged block keeps l0's attention type (local/global).
materialize(model, spec) -> a spec with "replace_blocks" / "drop" filled in, for lr_common.apply_variant."""
import copy, json, os
import numpy as np, torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

DIAG = '/opt/pretrain_next/layer_redundancy/results/diag_x24q.pt'
_co = None


def _route_co():
    global _co
    if _co is None:
        R = torch.load(DIAG, weights_only=False)
        _co = (R['co_k'].numpy(), R['cfg']['moe_layers'])
    return _co


def _hung(sim):
    r, c = linear_sum_assignment(-np.asarray(sim, dtype=np.float64))
    return c                                       # perm[e] = partner of e


@torch.no_grad()
def expert_perm(b0, bi, l0, li, how):
    """perm p: expert e of l0 <-> expert p[e] of li."""
    if how == 'route':
        co, moe = _route_co()
        return _hung(co[moe.index(l0), moe.index(li)])
    w0 = torch.cat([b0.ffn.w13.flatten(1), b0.ffn.w2.transpose(1, 2).flatten(1)], 1).float()
    wi = torch.cat([bi.ffn.w13.flatten(1), bi.ffn.w2.transpose(1, 2).flatten(1)], 1).float()
    return _hung((F.normalize(w0, dim=1) @ F.normalize(wi, dim=1).T).cpu().numpy())


@torch.no_grad()
def hidden_perm(w13_0, w13_i):
    """permutation of the hidden units of an SwiGLU MLP i to match MLP 0: Hungarian on cosine of [gate; up] rows."""
    f = w13_0.size(0) // 2
    a = torch.cat([w13_0[:f], w13_0[f:]], 1).float(); b = torch.cat([w13_i[:f], w13_i[f:]], 1).float()
    return torch.as_tensor(_hung((F.normalize(a, dim=1) @ F.normalize(b, dim=1).T).cpu().numpy()), device=w13_0.device)


def _perm_mlp(w13, w2, p):
    f = w13.size(-2) // 2
    return torch.cat([w13[..., :f, :][..., p, :], w13[..., f:, :][..., p, :]], -2), w2[..., :, p]


@torch.no_grad()
def aligned_copy(b0, bi, l0, li, match, align_hidden):
    """state dict of block bi with experts / hidden units permuted to line up with b0."""
    sd = {k: v.detach().clone() for k, v in bi.state_dict().items()}
    if b0.is_moe and bi.is_moe and match != 'none':
        p = torch.as_tensor(expert_perm(b0, bi, l0, li, match), device=sd['ffn.w13'].device)
        for k in ('ffn.w13', 'ffn.w2', 'ffn.router', 'ffn.bias'):
            sd[k] = sd[k][p]
    if align_hidden:
        if b0.is_moe and bi.is_moe:
            w13, w2 = sd['ffn.w13'], sd['ffn.w2']
            for e in range(w13.size(0)):
                hp = hidden_perm(b0.ffn.w13[e], w13[e])
                w13[e], w2[e] = _perm_mlp(w13[e], w2[e], hp)
            hp = hidden_perm(b0.ffn.shared.w13.weight, sd['ffn.shared.w13.weight'])
            sd['ffn.shared.w13.weight'], sd['ffn.shared.w2.weight'] = _perm_mlp(sd['ffn.shared.w13.weight'], sd['ffn.shared.w2.weight'], hp)
        elif not b0.is_moe and not bi.is_moe:
            hp = hidden_perm(b0.ffn.w13.weight, sd['ffn.w13.weight'])
            sd['ffn.w13.weight'], sd['ffn.w2.weight'] = _perm_mlp(sd['ffn.w13.weight'], sd['ffn.w2.weight'], hp)
    return sd


@torch.no_grad()
def merged_block(model, layers, how='avg', w=None, match='route', align_hidden=False):
    byi = {b.orig_index: b for b in model.blocks}
    bs = [byi[l] for l in layers]
    assert len({b.is_moe for b in bs}) == 1, 'merge dense with dense, MoE with MoE'
    sds = [{k: v.detach() for k, v in bs[0].state_dict().items()}] + [aligned_copy(bs[0], b, layers[0], l, match, align_hidden) for b, l in zip(bs[1:], layers[1:])]
    if how == 'avg':
        w = [1. / len(bs)] * len(bs)
    new = {}
    for k in sds[0]:
        if k.endswith('.load'):
            new[k] = sds[0][k]; continue
        ts = [s[k].float() for s in sds]
        if how == 'laco':
            v = ts[0] + sum(t - ts[0] for t in ts[1:])
        else:
            v = sum(wi * t for wi, t in zip(w, ts))
        new[k] = v.to(sds[0][k].dtype)
    nb = copy.deepcopy(bs[0])
    nb.load_state_dict(new)
    nb.orig_index = layers[0]
    nb.merged_from = list(layers)
    return nb


def materialize(model, spec):
    if not spec.get('merge'):
        return spec
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in spec.items() if k != 'merge'}
    out.setdefault('drop', []); out['replace_blocks'] = {}
    for m in spec['merge']:
        ls = m['layers']
        out['replace_blocks'][ls[0]] = merged_block(model, ls, m.get('how', 'avg'), m.get('w'), m.get('match', 'route'), m.get('align_hidden', False))
        out['drop'] = out['drop'] + ls[1:]
    return out
