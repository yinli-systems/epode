"""flag_eval_build.py: build() of flag_eval.py (HF port + bf16 weights, fp32 norms / router / balancing biases), importable."""
import json, sys, torch
import os
# EPODE_MODEL_DIR (12-04): /opt/flag_eval/model_np2 = the np2 port (Triton fast paths work at d=3072 on the A40); default the original
sys.path.insert(0, os.environ.get("EPODE_MODEL_DIR", "/opt/flag_eval/model"))
from modeling_epode import EpodeConfig, EpodeForCausalLM


def build(ck, cfgp):
    cfg = json.load(open(cfgp))
    sd = torch.load(ck, map_location="cpu", mmap=True, weights_only=False)["model"]
    sd = {k.replace("emb.base.", "emb."): v for k, v in sd.items() if not k.endswith(".load") and k != "head.weight" and not k.startswith("mtp_")}
    old = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            hf = EpodeForCausalLM(EpodeConfig(vocab_size=cfg["vocab"], moe_top_k=cfg["top_k"],
                                              **{k: v for k, v in cfg.items() if k not in ("vocab", "aux_alpha", "top_k")}))
    finally:
        torch.set_default_dtype(old)
    for n, p in hf.named_parameters():
        if p.dim() < 2 or n.endswith("router"): p.data = p.data.float()
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    missing = [m for m in missing if m != "head.weight"]
    if missing or unexpected:
        raise SystemExit(f"checkpoint does not match the HF port: missing {missing[:6]} unexpected {unexpected[:6]}")
    for n, b in hf.named_buffers():
        if n.endswith("ffn.bias") and n in sd: b.data = sd[n].float().cuda()
    return hf.eval()


