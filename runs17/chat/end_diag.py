#!/usr/bin/env python3
"""Why does Saga Chat loop under greedy decoding? (2026-11-22)
A. end-of-turn token: Saga's chat end is <|reserved_0|> (id 9), a token that never occurs in pretraining. With a tied head its
   output logit is h . e_9, so an untrained e_9 makes the model unable to put mass on "stop". Report the norm of e_9 (and of
   eot 0 / role ids 4,5) against the median row norm, in the base and in the SFT model.
B. teacher-forced p(end): for K looping and K clean IFEval replies of the SFT model, the probability of id 9 at every reply
   position (HF port, full forward). Clean replies: p(end) where the reply actually ended. Looping replies: the max p(end)
   anywhere and at line ends (a model that 'wants' to stop but never reaches argmax shows p(end) ~0.1-0.5 there).
usage: end_diag.py BASE.pt SFT.pt EXPORT_DIR IFEVAL_SAMPLES.jsonl [--k 24]"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
base, sft, exp, samples = sys.argv[1:5]; K = int(sys.argv[sys.argv.index('--k') + 1]) if '--k' in sys.argv else 24
END = 9


def emb_of(path):
    sd = torch.load(path, map_location='cpu', weights_only=False)
    sd = sd.get('model', sd) if isinstance(sd, dict) else sd
    for k, v in sd.items():
        if hasattr(v, 'dim') and v.dim() == 2 and v.shape[0] == 65536:
            return k, v.float()
    raise SystemExit('no 65536-row matrix in ' + path)


for nm, p in (('base', base), ('sft', sft)):
    k, E = emb_of(p); n = E.norm(dim=1)
    cos = torch.nn.functional.cosine_similarity
    print(json.dumps({'A': nm, 'key': k, 'median_norm': round(float(n.median()), 4),
                      'norm_0_eot': round(float(n[0]), 4), 'norm_4_user': round(float(n[4]), 4), 'norm_5_assistant': round(float(n[5]), 4),
                      'norm_9_end': round(float(n[END]), 4), 'norm_10': round(float(n[10]), 4),
                      'cos_9_0': round(float(cos(E[9:10], E[0:1])), 3)}), flush=True)
    del E

import hf_port
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(exp)
model = hf_port.build('saga7b', sft)
rows = [json.loads(l) for l in open(samples)]
resp = lambda r: r['resps'][0][0] if isinstance(r['resps'][0], list) else r['resps'][0]


def loops(t):
    w = t.split(); g = [' '.join(w[i:i + 8]) for i in range(max(0, len(w) - 8))]
    return bool(g) and len(set(g)) < 0.6 * len(g)


lp = [r for r in rows if loops(resp(r))][:K]; cl = [r for r in rows if not loops(resp(r))][:K]
for tag, group in (('loop', lp), ('clean', cl)):
    stats = []
    for r in group:
        prompt = tok.apply_chat_template([{'role': 'user', 'content': r['doc']['prompt']}], tokenize=False, add_generation_prompt=True)
        p_ids = tok.encode(prompt, add_special_tokens=False); g_ids = tok.encode(resp(r), add_special_tokens=False)[:900]
        ids = torch.tensor([p_ids + g_ids + ([END] if tag == 'clean' else [])], device='cuda')
        with torch.inference_mode():
            pr = model(input_ids=ids).logits[0].float().softmax(-1)
        P = pr[len(p_ids) - 1:len(p_ids) - 1 + len(g_ids) + (1 if tag == 'clean' else 0), END].tolist()
        nl = [i for i, t in enumerate(g_ids) if '\n' in tok.decode([t])]
        rank_end = None
        if tag == 'clean':
            row = pr[len(p_ids) - 1 + len(g_ids)]; rank_end = int((row > row[END]).sum())
        stats.append({'max_p_end': round(max(P), 4), 'argmax_pos': P.index(max(P)), 'len': len(g_ids),
                      'mean_p_end_at_newlines': round(sum(P[i + 1] for i in nl if i + 1 < len(P)) / max(1, len(nl)), 4),
                      'p_end_at_true_end': round(P[-1], 4) if tag == 'clean' else None, 'rank_end_at_true_end': rank_end,
                      'start': resp(r)[:60]})
    for s in stats[:8]: print(json.dumps({'B': tag, **s}, ensure_ascii=False))
    mx = sorted(s['max_p_end'] for s in stats)
    print(json.dumps({'B_summary': tag, 'n': len(stats), 'median_max_p_end': mx[len(mx) // 2],
                      'frac_max_p_end_gt_0.1': round(sum(x > 0.1 for x in mx) / len(mx), 2),
                      'median_p_end_true_end': sorted(s['p_end_at_true_end'] for s in stats)[len(stats) // 2] if tag == 'clean' else None}), flush=True)
