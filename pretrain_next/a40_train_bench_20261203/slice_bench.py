#!/usr/bin/env python3
"""slice_bench.py OUT_JSON.
The flagship training stack (MXFP8 / FA4 / DeepGEMM / owner) only runs on Blackwell, so this measures the same architecture with plain
PyTorch on Ampere: full_C width (d 3072, 24 heads / 4 KV, dense FFN 9216, 80 experts x 768 top-2 + shared 1536, vocab 65536, seq 4096)
through the HF port (modeling_epode.py, A40 switches: fused Triton paths off), forward + backward of a next-token loss on random tokens,
bf16 weights (fp32 norms / router), no optimizer step. Two slices -> per-MoE-layer cost and base cost (embedding, 2 dense layers, head):
  L3 = 2 dense + 1 MoE, L4 = 2 dense + 2 MoE;  full model (26 layers = 2 dense + 24 MoE) = L3 + 23 * (L4 - L3)
Micro-batch 1 and 2 sequences of 4096 tokens. Reports seconds per micro-batch, tokens/s, peak memory."""
import json, sys, time, torch
sys.path.insert(0, "/opt/flag_eval/model")
from modeling_epode import EpodeConfig, EpodeForCausalLM
cfg = json.load(open("/opt/flag_eval/full_C.json")); out = sys.argv[1]; R = {}
def make(nl):
    c = {k: v for k, v in cfg.items() if k not in ("vocab", "aux_alpha", "top_k")}; c["n_layer"] = nl
    old = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        m = EpodeForCausalLM(EpodeConfig(vocab_size=cfg["vocab"], moe_top_k=cfg["top_k"], **c))
    torch.set_default_dtype(old)
    for n, p in m.named_parameters():
        if p.dim() < 2 or n.endswith("router"): p.data = p.data.float()
        else: torch.nn.init.normal_(p, std=0.02)
    return m.train()
for nl in (3, 4):
    m = make(nl); npar = sum(p.numel() for p in m.parameters())
    for B in (1, 2):
        x = torch.randint(32, cfg["vocab"], (B, cfg["seq"]), device="cuda")
        try:
            torch.cuda.reset_peak_memory_stats(); ts = []
            for it in range(6):
                torch.cuda.synchronize(); t0 = time.time()
                loss = m(input_ids=x, labels=x).loss; loss.backward()
                torch.cuda.synchronize(); ts.append(time.time() - t0)
                m.zero_grad(set_to_none=True)
            s = sum(ts[2:]) / len(ts[2:])
            R[f"L{nl}_B{B}"] = dict(params_B=round(npar / 1e9, 3), sec_per_microbatch=round(s, 3), tok_s=round(B * cfg["seq"] / s),
                                    peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1))
        except torch.OutOfMemoryError:
            R[f"L{nl}_B{B}"] = "OOM"
        print("BENCH", nl, B, R[f"L{nl}_B{B}"], flush=True)
        torch.cuda.empty_cache()
    del m; torch.cuda.empty_cache()
for B in (1, 2):
    a, b = R.get(f"L3_B{B}"), R.get(f"L4_B{B}")
    if isinstance(a, dict) and isinstance(b, dict):
        moe = b["sec_per_microbatch"] - a["sec_per_microbatch"]; full = a["sec_per_microbatch"] + 23 * moe
        R[f"full_B{B}"] = dict(sec_per_moe_layer=round(moe, 3), full_model_sec_per_microbatch=round(full, 2), full_model_tok_s_per_gpu=round(B * cfg["seq"] / full))
        print("FULL", B, R[f"full_B{B}"], flush=True)
json.dump(R, open(out, "w"), indent=1); print("SLICE_BENCH_DONE", flush=True)
