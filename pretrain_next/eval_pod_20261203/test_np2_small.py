#!/usr/bin/env python3
"""test_np2_small.py (eval pod, A40; 2026-12-04): first check of the np2 port (model_np2/modeling_epode.py) on the flagship
shapes with random weights and a small footprint: 4 layers (2 dense, 2 MoE, one local and one global), d 3072, 24/4 heads (G = 6),
80 experts x 768, shared 1536, dense 9216, vocab cut to 8192 (embedding / head only). Same weights, two paths of the SAME module:
  torch  : MOE_FUSED = FUSED_STEP = FUSED_PREFILL = FAST_GEN = MOE_TGROUPED = False (the current eval setting)
  fast   : all Triton paths on (MOE_GROUPED stays off: torch._grouped_mm has no sm_86 kernel)
Checks: prefill logits for T = 48 (<= MOE_DENSE_MAX: Triton chosen-expert path), 700 and 1500 (grouped Triton GEMMs, crosses the
1024 window), with one left-padded row; greedy generation (FAST_GEN + FUSED_STEP) vs torch. Prints NP2SMALL {...}."""
import importlib.util, json, sys, time, torch
spec = importlib.util.spec_from_file_location("me_np2", "/opt/flag_eval/model_np2/modeling_epode.py"); M = importlib.util.module_from_spec(spec)
sys.modules["me_np2"] = M; spec.loader.exec_module(M)
torch.manual_seed(0)
cfg = dict(vocab_size=8192, d=3072, n_layer=4, n_head=24, n_kv=4, head_dim=128, n_dense=2, dense_ff=9216, n_exp=80, moe_top_k=2,
           exp_ff=768, shared_ff=1536, seq=4096, window=1024, global_every=4, rope_theta=1e5, rope_theta_global=1e6, softcap=30.0)
old = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
with torch.device("cuda"):
    m = M.EpodeForCausalLM(M.EpodeConfig(**cfg))
torch.set_default_dtype(old)
for n, p in m.named_parameters():
    if p.dim() < 2 or n.endswith("router"): p.data = p.data.float()
    else: p.data.normal_(0, 0.02)
for n, b in m.named_buffers():
    if n.endswith("ffn.bias"): b.data = (torch.randn_like(b.float()) * 0.01).cuda()
m.eval()
FLAGS = ("MOE_FUSED", "FUSED_STEP", "FUSED_PREFILL", "FAST_GEN", "MOE_TGROUPED")
def setp(fast):
    for f in FLAGS: setattr(M, f, bool(fast))
    M.MOE_GROUPED = False
R = {}
def logits(ids, am):
    with torch.no_grad():
        return m(input_ids=ids, attention_mask=am).logits.float()
for T in (48, 700, 1500):
    ids = torch.randint(1, 8192, (2, T), device="cuda"); am = torch.ones_like(ids); am[1, : T // 3] = 0
    setp(False); a = logits(ids, am); setp(True); t0 = time.time(); b = logits(ids, am); torch.cuda.synchronize()
    v = am.bool()
    pa, pb = torch.log_softmax(a[v], -1), torch.log_softmax(b[v], -1)
    R[f"T{T}"] = dict(maxabs=round((a[v] - b[v]).abs().max().item(), 4), logit_std=round(a[v].std().item(), 3),
                      kl=float(f"{(pa.exp() * (pa - pb)).sum(-1).mean().item():.2e}"), top1=round((a[v].argmax(-1) == b[v].argmax(-1)).float().mean().item(), 4))
prompt = torch.randint(1, 8192, (4, 40), device="cuda"); pm = torch.ones_like(prompt); pm[2, :7] = 0
outs = {}
for fast in (False, True):
    setp(fast)
    with torch.no_grad():
        outs[fast] = m.generate(input_ids=prompt, attention_mask=pm, max_new_tokens=32, do_sample=False, pad_token_id=0)[:, 40:]
R["gen_token_agree"] = round((outs[False] == outs[True]).float().mean().item(), 4)
R["gen_rows_identical"] = int((outs[False] == outs[True]).all(-1).sum().item())
R["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
print("NP2SMALL", json.dumps(R), flush=True)
