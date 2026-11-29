#!/usr/bin/env python3
"""epic15a19: count actual parameters by instantiating kf12_model.Model12 on the meta device (no GPU)."""
import json, sys, torch
import keyframe_train_take5_v4 as K, kf12_model as KF
out = {}
for p in sys.argv[1:]:
    c = K.Cfg()
    for k, v in json.load(open(p)).items():
        if k != 'rope_theta_global': setattr(c, k, v)
    with torch.device('meta'):
        m = KF.Model12(c)
    tot = sum(x.numel() for x in m.parameters())
    emb = m.emb.weight.numel() if hasattr(m.emb, 'weight') else 0
    moe_exp = sum(b.ffn.w13.numel() + b.ffn.w2.numel() for b in m.blocks if b.is_moe)
    per_exp = moe_exp / sum(c.n_exp for b in m.blocks if b.is_moe)
    active = tot - moe_exp + per_exp * c.top_k * sum(1 for b in m.blocks if b.is_moe)
    buffers = sum(x.numel() for x in m.buffers())
    out[p.split('/')[-1]] = dict(total_params=tot, active_params_incl_tied_head=int(active), embedding=emb,
                                 routed_expert_params=moe_exp, n_moe_layers=sum(1 for b in m.blocks if b.is_moe),
                                 tied=m.head.weight is m.emb.weight if hasattr(m, 'head') else None, buffers=buffers,
                                 n_tensors=len(list(m.parameters())))
print(json.dumps(out, indent=1))
