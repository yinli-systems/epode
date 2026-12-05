"""Ling-lite (v1) has norm_head=True: vLLM's BailingMoeForCausalLM._normalize_lm_head runs F.normalize on the CPU inside the forked
EngineCore, where torch's OpenMP pool is invalid ('pool INTERNAL ASSERT FAILED ... Invalid thread pool!'). Do the same normalisation on
the GPU (same op, same dtype) and hand the tensor back on the CPU. peer-eval pod, 2026-12-05."""
import os, sys
p = sys.argv[1]; s = open(p).read()
assert "_norm_on_gpu" not in s, "already patched"
old = '''            if norm_head and "lm_head.weight" in name:
                loaded_weight = F.normalize(loaded_weight, dim=0, p=2, eps=1e-7)'''
new = '''            if norm_head and "lm_head.weight" in name:   # _norm_on_gpu: CPU OpenMP pool is invalid in the forked EngineCore
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                loaded_weight = F.normalize(loaded_weight.to(dev), dim=0, p=2, eps=1e-7).cpu()'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
open(p + ".tmp", "w").write(s); os.replace(p + ".tmp", p); print("patched", p)
