#!/usr/bin/env python3
"""Put Saga 7B base (x24q.f16.pt, native state dict) into the HF layout of Saga-7B-Instruct_mix07 (same architecture) so both are
scored by the same code path. Strict: every HF tensor must map to exactly one native tensor of identical shape, else abort.
usage: x24q_to_hf.py X24Q_PT TEMPLATE_HF_DIR OUT_DIR"""
import sys, os, shutil, torch
from safetensors.torch import load_file, save_file
src, tpl, out = sys.argv[1:4]
sd = torch.load(src, map_location="cpu", weights_only=False)
for k in ("model", "state_dict", "module"):
    if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict): sd = sd[k]
sd = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v for k, v in sd.items() if torch.is_tensor(v)}
ref = load_file(f"{tpl}/model.safetensors")
ALIAS = {"emb.weight": "emb.base.weight"}   # native wraps the embedding (emb.base); HF ties head to emb, so native head must equal it
if "head.weight" in sd and "emb.base.weight" in sd:
    assert torch.equal(sd["head.weight"], sd["emb.base.weight"]), "ABORT: untied head differs from embedding; tied HF layout would lose it"
def cands(hk):
    yield hk
    if hk in ALIAS: yield ALIAS[hk]
    for p in ("model.", "transformer."):
        if hk.startswith(p): yield hk[len(p):]
    yield "model." + hk
outsd, miss = {}, []
for hk, rv in ref.items():
    m = next((c for c in cands(hk) if c in sd), None)
    if m is None or tuple(sd[m].shape) != tuple(rv.shape): miss.append((hk, m, tuple(rv.shape), tuple(sd[m].shape) if m else None)); continue
    outsd[hk] = sd[m].to(rv.dtype).contiguous()
print("hf tensors", len(ref), "mapped", len(outsd), "native tensors", len(sd))
if miss:
    for x in miss[:20]: print("MISS", x)
    sys.exit("ABORT: key/shape mismatch, nothing written")
os.makedirs(out, exist_ok=True)
for f in os.listdir(tpl):
    if f != "model.safetensors" and not f.startswith(("MD5", "README", "__pycache__")): shutil.copy(f"{tpl}/{f}", out)
save_file(outsd, f"{out}/model.safetensors", metadata={"format": "pt"})
print("WROTE", out)
