#!/usr/bin/env python3
"""Which tokens does a (trained) transplant branch send to its experts, and does training keep Qwen's routing?

On the aligned eval positions of align_docs.jsonl (saga_s11.pt / qwen_q13.pt from extract_pairs.py):
  * per domain group: share of tokens with >= 1 transplanted expert active, mean gate weight, per-expert hit rate,
    for the arm's initial branch and for the trained branch (ckpt/RUN_branch.pt);
  * routing agreement with real Qwen: for each transplanted expert, P(expert active on W_in x | Qwen activates it on its
    real input) and the reverse, before and after training;
  * the 15 most frequent tokens (decoded tok17 piece of the token that ENDS at the aligned position) per expert;
  * branch output norm ratio |alpha * branch| / |Saga MoE output| per group after training.
usage: gate_tokens.py OUT.json RUN [RUN ...]
"""
import json, sys
from collections import Counter
import torch
import torch.nn.functional as F
import et_common as C
import transplant_train as TT

out_path, runs = sys.argv[1], sys.argv[2:]
t17, tq = C.tokenizers()
docs = C.load_docs()
tok_at = []
for d in docs:
    p = C.pair_doc(d['text'], t17, tq)
    ids = [0] + p['s_ids']
    tok_at += [ids[s] for s in p['s_pos']]
tok_at = torch.tensor(tok_at)
S = torch.load(f'{C.W}/data/saga_s11.pt', weights_only=False)
G = ['en', 'code', 'math', 'zh']
ev = S['split']
res = {}
for run in runs:
    br = torch.load(f'{C.W}/ckpt/{run}_branch.pt', weights_only=False)
    arm = torch.load(br['arm'], weights_only=False)
    Q = torch.load(f"{C.W}/data/qwen_q{arm['qwen_layer']}.pt", weights_only=False) if arm['gate']['mode'] == 'qwen' else None
    moe = torch.load(f"{C.W}/data/qwen_l{arm['qwen_layer']}_moe.pt", weights_only=False) if Q is not None else None
    r = {}
    for state in ('init', 'trained'):
        m = TT.TransplantFFN(torch.nn.Identity(), arm).cuda()
        if state == 'trained':
            with torch.no_grad():
                for n, p in m.named_parameters():
                    if n in br['trainable']:
                        p.copy_(br['trainable'][n].to(p.dtype))
        if m.mode == 'none':
            continue
        rs = {}
        for gi, g in enumerate(G):
            sel = (S['group'] == gi) & ev
            x = S['saga_x'][sel].cuda()
            with torch.no_grad():
                u = F.linear(x.bfloat16(), m.W_in.bfloat16()) + m.b_in.bfloat16()
                gw = torch.cat([m.gates(u[i:i + 8192]) for i in range(0, len(u), 8192)])
                d = dict(tok_any=round(float((gw > 0).any(-1).float().mean()), 4), gate_sum=round(float(gw.sum(-1).mean()), 4),
                         hit=[round(float(v), 4) for v in (gw > 0).float().mean(0)])
                if Q is not None:
                    qx = Q['qwen_x'][sel].cuda().float()
                    p = F.softmax(qx @ moe['gate'].cuda().float().T, -1); tv, ti = p.topk(8, -1)
                    real = (ti.unsqueeze(-1) == torch.tensor(arm['gate']['sel'], device='cuda')).any(1)     # (N, n) Qwen really uses expert j
                    mine = gw > 0
                    d['p_mine_given_real'] = [round(float((mine[:, j] & real[:, j]).sum() / real[:, j].sum().clamp(min=1)), 4) for j in range(mine.shape[1])]
                    d['p_real_given_mine'] = [round(float((mine[:, j] & real[:, j]).sum() / mine[:, j].sum().clamp(min=1)), 4) for j in range(mine.shape[1])]
                if state == 'trained':
                    bo, _ = torch.cat([m.branch(x[i:i + 8192])[0] for i in range(0, len(x), 8192)]), None
                    so = S['saga_o'][sel].cuda().float()
                    d['alpha_branch_over_saga_rms'] = round(float(abs(float(m.alpha)) * bo.float().pow(2).mean().sqrt() / so.pow(2).mean().sqrt()), 5)
                    toks = tok_at[sel.nonzero()[:, 0]]
                    d['top_tokens'] = [[t17.id_to_token(int(t)) for t, _ in Counter(toks[(gw[:, j] > 0).cpu()].tolist()).most_common(15)] for j in range(gw.shape[1])]
            rs[g] = d
        r[state] = rs
    r['alpha'] = float(br['trainable']['alpha'])
    res[run] = r
    print(run, json.dumps({s: {g: (v['tok_any'], v.get('alpha_branch_over_saga_rms')) for g, v in r[s].items()} for s in ('init', 'trained') if s in r}), flush=True)
json.dump(res, open(out_path, 'w'), indent=1, ensure_ascii=False)
