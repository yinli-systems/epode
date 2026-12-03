#!/usr/bin/env python3
"""export_eval_ckpt.py.
Merge the pair-mode shards of a flagship checkpoint (RUN/step_NNNNNNN.pt.rank{0,1}.pt, written by train_owner_generic.py; same layout
merge_pair_ckpt.py handles: per-rank 'model' = owned fp32 masters, 'owner' map, cfg, rope) and keep only what evaluation needs:
  >= 2-D weights in bf16; 1-D parameters (norms, value-residual lambdas), router weights and MoE balancing biases (ffn.bias) in fp32 -
  exactly the dtypes build_direct (lm_eval17.py) uses; MTP heads and '.load' counters dropped; no optimizer / data-loader state.
Output dict(model=..., step, cfg, rope, eval_export=True): ~31 GB for full_C_d3072_L26_e80x768k2.
usage: export_eval_ckpt.py RUN/step_0001000.pt OUT.pt"""
import glob, sys, time, torch
t0 = time.time(); base, out = sys.argv[1:3]
shards = sorted(glob.glob(f"{base}.rank*.pt"))
S = [torch.load(f, map_location="cpu", weights_only=False, mmap=True) for f in shards]
world = S[0]["world"]
if len(S) != world or sorted(s["rank"] for s in S) != list(range(world)):
    raise SystemExit(f"need {world} shards, found {shards}")
owner = S[0]["owner"]; model = {}
for s in S:
    for k, v in s["model"].items():
        if k in model: raise SystemExit(f"{k} present in two shards")
        model[k] = v
missing = [n for n in owner if n not in model and not (n == "head.weight" and "emb.base.weight" in model)]
if missing: raise SystemExit(f"missing tensors: {missing[:5]}")
sd, n32, n16 = {}, 0, 0
for k, v in model.items():
    if not torch.is_tensor(v) or k.endswith(".load") or k.startswith("mtp_"): continue
    if v.dim() < 2 or "router" in k or k.endswith("ffn.bias"):
        sd[k] = v.float().contiguous(); n32 += v.numel()
    else:
        sd[k] = v.to(torch.bfloat16).contiguous(); n16 += v.numel()
r0 = next(s for s in S if s["rank"] == 0)
torch.save(dict(model=sd, step=r0["step"], cfg=r0.get("cfg"), rope=r0.get("rope"), eval_export=True), out + ".tmp")
import os; os.replace(out + ".tmp", out)
print(f"EXPORTED {out} step {r0['step']} tensors {len(sd)} bf16 {n16/1e9:.2f}B fp32 {n32/1e6:.1f}M params, {time.time()-t0:.0f} s", flush=True)
