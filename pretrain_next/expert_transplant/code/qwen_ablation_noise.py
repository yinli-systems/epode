#!/usr/bin/env python3
"""Expert ablation in Qwen with a noise floor (follow-up of extract_pairs.py, whose single-expert ΔNLL were ~1e-4, mixed sign).

Qwen's own next-token NLL on DOCS 'fit' documents per group (en / code / math), per document, for:
  base; each single expert among the top-24 by routing mass; joint removal of the top-8 / top-16 / top-32 by mass;
  joint removal of the arm-T experts; 3 draws of 8 random experts (null for a group of 8); 2 placebo single ablations
  (the two experts with the LOWEST routing mass: removing them changes almost nothing by construction).
Noise floor of a ΔNLL: paired standard error over documents, SE = sd(per-doc ΔNLL weighted by tokens) / sqrt(n_docs)
(document-level, because tokens of one document are correlated). An expert counts as valuable only if Δ > 2 SE.
usage: qwen_ablation_noise.py QWEN_LAYER [ARM_T_EXPERTS e.g. 1,2,3]   -> $W/results/qwen_l{L}_ablation_noise.json
"""
import json, sys, time, types
import numpy as np, torch
import torch.nn.functional as F
import et_common as C

Lq = int(sys.argv[1]); T_SEL = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else []
DOCS = 80
t0 = time.time()
t17, tq = C.tokenizers()
val = json.load(open(f'{C.W}/results/qwen_l{Lq}_expert_value.json'))
mass = np.array([sum(val['mass'][g][e] for g in ('en', 'code', 'math')) / 3 for e in range(128)])
order = list(np.argsort(-mass))
docs = {g: [C.pair_doc(d['text'], t17, tq)['q_ids'] for d in C.load_docs([g], 'fit')][:DOCS] for g in ('en', 'code', 'math')}
qm = C.load_qwen()
mlp = qm.model.layers[Lq].mlp
ABL = {'set': ()}


def moe_forward(s, hidden_states):
    bsz, sl, hd = hidden_states.shape
    hs = hidden_states.view(-1, hd)
    router_logits = s.gate(hs)
    rw = F.softmax(router_logits, dim=1, dtype=torch.float)
    rw, sel = torch.topk(rw, s.top_k, dim=-1)
    rw /= rw.sum(dim=-1, keepdim=True)
    for e in ABL['set']:
        rw = rw.masked_fill(sel == e, 0.)
    rw = rw.to(hs.dtype)
    out = torch.zeros((bsz * sl, hd), dtype=hs.dtype, device=hs.device)
    mask = F.one_hot(sel, num_classes=s.num_experts).permute(2, 1, 0)
    for ei in torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero():
        idx, top_x = torch.where(mask[ei].squeeze(0))
        out.index_add_(0, top_x, (s.experts[ei](hs[None, top_x].reshape(-1, hd)) * rw[top_x, idx, None]).to(hs.dtype))
    return out.view(bsz, sl, hd), router_logits


mlp.forward = types.MethodType(moe_forward, mlp)


@torch.no_grad()
def per_doc():
    """-> {group: (sum NLL per doc, tokens per doc)}"""
    out = {}
    for g, ds in docs.items():
        s_, n_ = [], []
        for b in range(0, len(ds), 16):
            ch = ds[b:b + 16]; Lm = max(map(len, ch))
            ids = torch.full((len(ch), Lm), 151643, dtype=torch.long); att = torch.zeros_like(ids)
            for i, q in enumerate(ch):
                ids[i, :len(q)] = torch.tensor(q); att[i, :len(q)] = 1
            ids, att = ids.cuda(), att.cuda()
            lg = qm(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1].float()
            t, m = ids[:, 1:], att[:, 1:].bool()
            nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t.reshape(-1), reduction='none').view(t.shape) * m
            s_ += nll.sum(1).tolist(); n_ += m.sum(1).tolist()
        out[g] = (np.array(s_), np.array(n_))
    return out


base = per_doc()


def delta(cur):
    r = {}
    for g in docs:
        (sb, n), (sc, _) = base[g], cur[g]
        d_doc = (sc - sb) / n                                    # per-doc mean ΔNLL
        w = n / n.sum()
        d = float(((sc - sb).sum()) / n.sum())
        se = float(np.sqrt(np.sum(w ** 2 * (d_doc - d) ** 2) * len(n) / (len(n) - 1)))
        r[g] = dict(d=round(d, 5), se=round(se, 5), z=round(d / se, 2) if se > 0 else None)
    return r


res = dict(layer=Lq, docs_per_group=DOCS, base={g: round(float(base[g][0].sum() / base[g][1].sum()), 5) for g in docs}, single={}, groups={})
for e in order[:24] + order[-2:]:
    ABL['set'] = (int(e),)
    res['single'][int(e)] = dict(mass=round(float(mass[e]), 5), placebo=bool(e in order[-2:]), **delta(per_doc()))
    print('single', int(e), res['single'][int(e)], round(time.time() - t0), flush=True)
rng = np.random.default_rng(0)
groups = {'top8_mass': order[:8], 'top16_mass': order[:16], 'top32_mass': order[:32], 'top64_mass': order[:64]}
if T_SEL:
    groups['arm_T'] = T_SEL
for i in range(3):
    groups[f'random8_{i}'] = list(rng.choice(128, 8, replace=False))
for name, s in groups.items():
    ABL['set'] = tuple(int(e) for e in s)
    res['groups'][name] = dict(experts=[int(e) for e in s], mass_share=round(float(mass[list(s)].sum()), 4), **delta(per_doc()))
    print('group', name, res['groups'][name], round(time.time() - t0), flush=True)
ABL['set'] = ()
sig = {e: v for e, v in res['single'].items() if not v['placebo'] and any(v[g]['z'] is not None and v[g]['z'] > 2 for g in docs)}
res['singles_above_2se'] = sorted(sig)
res['seconds'] = round(time.time() - t0)
json.dump(res, open(f'{C.W}/results/qwen_l{Lq}_ablation_noise.json', 'w'), indent=1)
print('done', res['seconds'], 'singles above 2 SE in any group:', res['singles_above_2se'])
