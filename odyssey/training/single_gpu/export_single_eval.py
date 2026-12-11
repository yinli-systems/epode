#!/usr/bin/env python3
"""export_single_eval.py SINGLE_CKPT OUT.pt: evaluation export of a single-process Odyssey checkpoint (model, optimiser and data
state): weights with >= 2 dimensions in bf16; 1-D parameters, routers and MoE balancing biases (ffn.bias) in fp32; load counters and
MTP heads dropped; no optimiser or data state."""
import os, sys, time, torch
t0 = time.time(); src, out = sys.argv[1:3]
c = torch.load(src, map_location="cpu", mmap=True, weights_only=False)
sd, n32, n16 = {}, 0, 0
for k, v in c["model"].items():
    if not torch.is_tensor(v) or k.endswith(".load") or k.startswith("mtp_"): continue
    if v.dim() < 2 or "router" in k or k.endswith("ffn.bias"): sd[k] = v.float().contiguous(); n32 += v.numel()
    else: sd[k] = v.to(torch.bfloat16).contiguous(); n16 += v.numel()
torch.save(dict(model=sd, step=c["step"], cfg=c.get("cfg"), rope=c.get("rope"), eval_export=True), out + ".tmp")
os.replace(out + ".tmp", out)
print(f"EXPORTED {out} step {c['step']} tensors {len(sd)} bf16 {n16/1e9:.2f}B fp32 {n32/1e6:.1f}M params, {time.time()-t0:.0f} s", flush=True)
