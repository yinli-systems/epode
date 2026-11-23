"""Export a tested model soup with checkpoint-native RoPE and no optimizer.

Use only checkpoints descended from the same architecture and same RoPE.
Never overwrite existing artifacts; atomic export to a persistent path.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert 0.0 < a.alpha < 1.0
    out = Path(a.out)
    tmp = Path(str(out) + ".part")
    assert not out.exists() and not tmp.exists(), "Refuse to overwrite"
    for src in (a.base, a.target):
        assert Path(src).is_file()
    t0 = time.time()
    x = torch.load(a.base, map_location="cpu", mmap=True, weights_only=False)
    y = torch.load(a.target, map_location="cpu", mmap=True, weights_only=False)
    assert (x.get("rope") or {}) == (y.get("rope") or {}), "RoPE mismatch"
    assert x["model"].keys() == y["model"].keys(), "Weight key mismatch"
    m = {}
    n_param = 0
    for name, v in x["model"].items():
        w = y["model"][name]
        assert v.shape == w.shape and v.dtype == w.dtype, name
        if v.is_floating_point():
            z = torch.lerp(v.float(), w.float(), a.alpha).to(dtype=v.dtype)
            assert torch.isfinite(z).all().item(), name
            n_param += z.numel()
        else:
            assert torch.equal(v, w), name
            z = v.clone()
        m[name] = z
    payload = {"model": m, "rope": x.get("rope") or {},
               "cfg": x.get("cfg"), "step": None,
               "soup": {"base": a.base, "target": a.target,
                        "alpha": a.alpha, "elements": n_param}}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, tmp)
    os.replace(tmp, out)
    d = hashlib.sha256()
    with out.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            d.update(chunk)
    print("SOUP_EXPORT_VERIFIED", json.dumps({"path": str(out),
          "bytes": out.stat().st_size, "sha256": d.hexdigest(),
          "elements": n_param, "alpha": a.alpha,
          "elapsed_s": round(time.time()-t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
