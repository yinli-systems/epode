#!/usr/bin/env python3
"""Step 1b/2 data: paired hidden states of one Saga MoE layer Ls and one Qwen layer Lq on ALL aligned positions of
align_docs.jsonl, the Qwen layer's MoE weights, and Qwen-side expert value measurements.

Several Qwen layers per run (one Qwen load). Saved ($W/data/saga_s{Ls}.pt and $W/data/qwen_q{Lq}.pt, bf16):
  saga_x  = Saga block Ls n2 output (normalised MoE input)     saga_r = n2 input (residual stream at the MoE)
  saga_o  = Saga MoE output (routed + shared)
  qwen_x  = Qwen layer Lq post_attention_layernorm output (normalised MoE input)   qwen_r = its input (residual stream)
  qwen_o  = Qwen MoE output; group / split / doc id per position
$W/data/qwen_l{Lq}_moe.pt: gate (128, d), w13 (128, 2*768, d) = [gate_proj; up_proj], w2 (128, d, 768), post-attn norm weight.
Expert value ($W/results/qwen_l{Lq}_expert_value.json), on en/code/math 'fit' documents:
  mass    = mean renormalised top-8 routing weight of each expert (0 where not selected), per group
  energy  = mean squared norm of its weighted output w_j * E_j(x), per group
  ablation= increase of Qwen's own next-token NLL when expert j is removed at layer Lq (its weight set to 0, the other
            selected experts keep theirs), for the TOP_ABL experts by mass, on ABL_DOCS documents per group.
usage: extract_pairs.py SAGA_LAYER QWEN_LAYER[,QWEN_LAYER...]
"""
import json, sys, time, types
import torch
import torch.nn.functional as F
import et_common as C

Ls, LQS = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(',')]
TOP_ABL, ABL_DOCS = 24, 40
t0 = time.time()
t17, tq = C.tokenizers()
docs = C.load_docs()
pairs = [dict(C.pair_doc(d['text'], t17, tq), group=d['group'], split=d['split'], doc=i) for i, d in enumerate(docs)]
meta = dict(group=torch.tensor([['en', 'code', 'math', 'zh'].index(p['group']) for p in pairs for _ in p['s_pos']], dtype=torch.int8),
            split=torch.tensor([p['split'] == 'eval' for p in pairs for _ in p['s_pos']], dtype=torch.bool),
            doc=torch.tensor([p['doc'] for p in pairs for _ in p['s_pos']], dtype=torch.int32))
print('positions', len(meta['group']), flush=True)
saga, c = C.load_saga()
b = saga.blocks[Ls]
S = C.saga_states(saga, c, pairs, dict(saga_x=(b.n2, 'out'), saga_r=(b.n2, 'in'), saga_o=(b.ffn, 'out')))
del saga; torch.cuda.empty_cache()
print('saga done', round(time.time() - t0), flush=True)
torch.save(dict(Ls=Ls, **S, **meta), f'{C.W}/data/saga_s{Ls}.pt')

qm = C.load_qwen()
print('qwen loaded', round(time.time() - t0), flush=True)
for Lq in LQS:
    L = qm.model.layers[Lq]
    ABL = {'set': ()}
    Q = C.qwen_states(qm, pairs, dict(qwen_x=(L.post_attention_layernorm, 'out'), qwen_r=(L.post_attention_layernorm, 'in'), qwen_o=(L.mlp, 'out')),
                      stop_module=L)
    print('qwen done', round(time.time() - t0), flush=True)
    torch.save(dict(Lq=Lq, **Q), f'{C.W}/data/qwen_q{Lq}.pt')
    mlp = L.mlp
    moe = dict(gate=mlp.gate.weight.detach().cpu().clone(), norm=L.post_attention_layernorm.weight.detach().float().cpu().clone(),
               w13=torch.stack([torch.cat([e.gate_proj.weight, e.up_proj.weight]) for e in mlp.experts]).detach().cpu().clone(),
               w2=torch.stack([e.down_proj.weight for e in mlp.experts]).detach().cpu().clone(), layer=Lq, src=C.QWEN)
    torch.save(moe, f'{C.W}/data/qwen_l{Lq}_moe.pt')
    print('saved pairs + moe', round(time.time() - t0), flush=True)

    # ---------------- expert value: mass / energy on aligned fit positions of en/code/math (Qwen's own routing on qwen_x)
    E, k = 128, 8
    gate = moe['gate'].cuda().float()
    w13, w2 = moe['w13'].cuda(), moe['w2'].cuda()
    val = dict(layer=Lq, mass={}, energy={}, ablation={})
    for gi, g in enumerate(('en', 'code', 'math', 'zh')):
        sel = (meta['group'] == gi) & ~meta['split']
        x = Q['qwen_x'][sel][::2].cuda()
        mass = torch.zeros(E, device='cuda', dtype=torch.float64); en = torch.zeros(E, device='cuda', dtype=torch.float64)
        for s in range(0, len(x), 8192):
            xb = x[s:s + 8192]
            p = F.softmax(xb.float() @ gate.T, -1)
            tv, ti = p.topk(k, -1); tv = tv / tv.sum(-1, keepdim=True)
            wfull = torch.zeros_like(p).scatter_(1, ti, tv)
            mass += wfull.sum(0).double()
            for e in range(E):
                m = wfull[:, e] > 0
                if m.any():
                    h = xb[m] @ w13[e].T
                    a, bb = h.chunk(2, -1)
                    o = (F.silu(a) * bb) @ w2[e].T
                    en[e] += (o.float().pow(2).sum(-1) * wfull[m, e].pow(2)).sum().double()
        val['mass'][g] = (mass / len(x)).tolist(); val['energy'][g] = (en / len(x)).tolist()
    print('mass/energy done', round(time.time() - t0), flush=True)

    # ---------------- ablation in Qwen: remove one expert at layer Lq, Qwen NLL on fit docs of en/code/math
    ABL = {'set': ()}


    def moe_forward(s, hidden_states):                  # HF Qwen3MoeSparseMoeBlock.forward, plus zeroing of ABL['set']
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


    orig_forward = mlp.forward
    mlp.forward = types.MethodType(moe_forward, mlp)
    abl_docs = {g: [p for p in pairs if p['group'] == g and p['split'] == 'fit'][:ABL_DOCS] for g in ('en', 'code', 'math')}


    @torch.no_grad()
    def nll(group_docs):
        tot, n = 0., 0
        for s in range(0, len(group_docs), 16):
            ch = group_docs[s:s + 16]
            Lm = max(len(p['q_ids']) for p in ch)
            ids = torch.full((len(ch), Lm), 151643, dtype=torch.long); att = torch.zeros_like(ids)
            for i, p in enumerate(ch):
                ids[i, :len(p['q_ids'])] = torch.tensor(p['q_ids']); att[i, :len(p['q_ids'])] = 1
            ids, att = ids.cuda(), att.cuda()
            lg = qm(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1].float()
            t = ids[:, 1:]; m = att[:, 1:].bool()
            tot += float(F.cross_entropy(lg[m], t[m], reduction='sum')); n += int(m.sum())
        return tot / n


    base = {g: nll(d) for g, d in abl_docs.items()}
    val['ablation']['base_nll'] = base
    mass3 = torch.tensor([sum(val['mass'][g][e] for g in ('en', 'code', 'math')) / 3 for e in range(E)])
    cand = mass3.argsort(descending=True)[:TOP_ABL].tolist()
    val['ablation']['candidates'] = cand
    val['ablation']['delta'] = {}
    for e in cand:
        ABL['set'] = (e,)
        val['ablation']['delta'][e] = {g: round(nll(d) - base[g], 5) for g, d in abl_docs.items()}
        print('ablate', e, val['ablation']['delta'][e], round(time.time() - t0), flush=True)
    ABL['set'] = ()
    # all 8 top candidates by ablation removed together (how much of the layer they carry)
    top8 = sorted(cand, key=lambda e: -sum(val['ablation']['delta'][e].values()))[:8]
    ABL['set'] = tuple(top8)
    val['ablation']['top8_by_ablation'] = top8
    val['ablation']['top8_joint_delta'] = {g: round(nll(d) - base[g], 5) for g, d in abl_docs.items()}
    ABL['set'] = ()
    val['seconds'] = round(time.time() - t0)
    json.dump(val, open(f'{C.W}/results/qwen_l{Lq}_expert_value.json', 'w'), indent=1)
    mlp.forward = orig_forward
    del Q; torch.cuda.empty_cache()
    print('done', val['seconds'], 'top8', top8, val['ablation']['top8_joint_delta'], flush=True)
