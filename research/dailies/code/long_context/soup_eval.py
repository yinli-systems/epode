"""Evaluate an exact parameter interpolation without writing temporary 13GB checkpoints.

The two checkpoints must be fine-tune descendants with identical architecture
and RoPE metadata. Evaluates the original trainer's entire 28,157-item MC set.
This is a *diagnostic*: no checkpoint is promoted automatically.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from unibench_ropeaware import KF, K, EVALSET


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert 0.0 < a.alpha < 1.0
    t0 = time.time()
    torch.set_grad_enabled(False)
    model = KF(a.base)
    base_ck = torch.load(a.base, map_location="cpu", mmap=True, weights_only=False)
    new_ck = torch.load(a.target, map_location="cpu", mmap=True, weights_only=False)
    assert (base_ck.get("rope") or {}) == (new_ck.get("rope") or {}), "RoPE mismatch"
    src = model.m.state_dict()
    tgt = new_ck["model"]
    assert src.keys() == tgt.keys(), "State dict mismatch"
    tensors = 0
    mixed = 0
    with torch.no_grad():
        for name, tensor in src.items():
            other = tgt[name]
            assert tensor.shape == other.shape, name
            if not torch.is_floating_point(tensor):
                assert torch.equal(tensor.cpu(), other.cpu()), name
                continue
            tensor.lerp_(other.to(tensor.device, dtype=tensor.dtype,
                                  non_blocking=True), a.alpha)
            tensors += tensor.numel()
            mixed += 1
    del base_ck, new_ck
    torch.cuda.synchronize()
    print("SOUP_READY", json.dumps({"alpha": a.alpha,
          "mixed_tensors": mixed, "mixed_elements": tensors,
          "setup_s": round(time.time()-t0, 1)}), flush=True)
    t1 = time.time()
    scores, diag = model.mc(EVALSET)
    result = {"experiment": "exact_parameter_interpolation", "base": a.base,
              "target": a.target, "alpha": a.alpha, "mc": scores, "mc_diag": diag,
              **K.avg8(scores), "core_avg": K.core_avg(scores),
              "setup_s": round(t1-t0, 1), "mc_s": round(time.time()-t1, 1),
              "mixed_elements": tensors}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
    print("SOUP_DONE", json.dumps({"alpha": a.alpha, "avg8": result["avg8"],
                                  "core_avg": result["core_avg"],
                                  "mc": scores}), flush=True)


if __name__ == "__main__":
    main()
