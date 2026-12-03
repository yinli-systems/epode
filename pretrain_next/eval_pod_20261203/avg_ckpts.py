#!/usr/bin/env python3
"""avg_ckpts.py OUT IN1 IN2 [IN3 ...].

Uniform weight average of flagship eval exports (torch.save dict(model=sd, step, cfg, rope, eval_export=True)). Every floating tensor is
summed in fp32 and cast back to its own dtype (bf16 weights, fp32 norms/router stay fp32); non-float tensors are copied from IN1. Keys,
shapes, cfg and rope must match exactly or nothing is written. Inputs are memory-mapped, so peak RAM ~ one fp32 tensor + the output.
"""
import sys, time, torch

out, ins = sys.argv[1], sys.argv[2:]
assert len(ins) >= 2, "need at least two checkpoints"
t0 = time.time()
cks = [torch.load(p, map_location="cpu", mmap=True, weights_only=False) for p in ins]
k0 = list(cks[0]["model"].keys())
for c, p in zip(cks[1:], ins[1:]):
    assert list(c["model"].keys()) == k0, f"key mismatch in {p}"
    assert c.get("cfg") == cks[0].get("cfg") and c.get("rope") == cks[0].get("rope"), f"cfg/rope mismatch in {p}"
sd, nf = {}, 0
for k in k0:
    v = cks[0]["model"][k]
    for c in cks[1:]:
        assert c["model"][k].shape == v.shape, f"shape mismatch {k}"
    if v.is_floating_point():
        acc = v.float().clone()
        for c in cks[1:]:
            acc += c["model"][k].float()
        sd[k] = (acc / len(cks)).to(v.dtype); nf += v.numel()
    else:
        sd[k] = v.clone()
steps = [c.get("step") for c in cks]
torch.save(dict(model=sd, step=max(steps), avg_of=steps, cfg=cks[0].get("cfg"), rope=cks[0].get("rope"), eval_export=True), out + ".tmp")
import os; os.replace(out + ".tmp", out)
print(f"AVG_DONE {out} of steps {steps}: {len(k0)} tensors, {nf/1e9:.2f}B float params averaged in {time.time()-t0:.0f} s", flush=True)
