#!/usr/bin/env python3
"""router_tie_probe.py CKPT CFG OUT_JSON (eval pod, one GPU, ~2-4 min; 2026-12-05 00:45 Dubai, = add a routing-tie metric
to every checkpoint eval). Why: the 12-01 codegrpo5 KL explosion came from ONE token whose routing was a near-tie in 9 of 22 layers: trainer
and vLLM picked different experts, log-ratio +12.2 (posttrain_small/README_zh.md 10.10). The flagship's first MoE layers have score gaps of
~1e-3 (ROUTER_DIAG_zh.md), i.e. many near-ties. Routing (modeling_epode.MoE): scores = sigmoid(router @ x) in fp32, experts = top-k of
(scores + balancing bias). On the frozen fresh_bpb_v1 documents (new en/zh Wikipedia, Math SE, arXiv math, GitHub code; ~0.5M tokens, packed
into 1024-token rows) this measures per MoE layer:
  gap        = (k-th best) - (k+1-th best) of scores + bias, i.e. how far the selection is from changing; median, and the share of tokens
               with gap < 1e-4 / 1e-3 / 1e-2 (near-tie rates)
  flip_bf16  = share of tokens whose top-k SET changes when the router input and weight are bf16 instead of fp32 (a realistic numeric
               mismatch, e.g. an inference engine) -> the rate at which train / inference routing disagree
  top1       = mean selected score (decisiveness); load cv on this text
and per token: the share of tokens with >= 1 flipped layer (of all MoE layers / of the first 3). Prints ROUTERTIE {...}."""
import glob, json, os, sys, time
# the fused prefill path calls MoE.fused_tail directly (no MoE.forward, so no forward hook): this probe always runs the torch path
for _k in ("EPODE_FUSED_PREFILL", "EPODE_FUSED_STEP", "EPODE_MOE_FUSED", "EPODE_MOE_TGROUPED", "EPODE_MOE_GROUPED", "EPODE_FAST_GEN"): os.environ[_k] = "0"
import torch, torch.nn.functional as F
sys.path.insert(0, "/opt/flag_eval")
from flag_eval_build import build
from tokenizers import Tokenizer
ck, cfgp, out = sys.argv[1:4]
cfg = json.load(open(cfgp)); K, E = cfg["top_k"], cfg["n_exp"]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
stream = []
for f in sorted(glob.glob("/opt/flag_eval/fresh_bpb_v1/*.jsonl")):
    for l in open(f): stream += [0] + tok.encode(json.loads(l)["text"], add_special_tokens=False).ids[:1023]
SEQ = 1024; rows = [stream[i:i + SEQ] for i in range(0, len(stream) - SEQ + 1, SEQ)]
m = build(ck, cfgp)
moes = [mod for _, mod in m.named_modules() if mod.__class__.__name__ == "MoE"]; L = len(moes)
A = [dict(n=0, t4=0, t3=0, t2=0, flip=0, top1=0.0, load=torch.zeros(E, dtype=torch.float64), gaps=[]) for _ in range(L)]
cur = {}
def mk(li):
    def hook(module, args):
        x = args[0].reshape(-1, args[0].shape[-1]); b = module.bias.float()
        sc = torch.sigmoid(F.linear(x.float(), module.router.float())); sel = sc + b
        top = torch.topk(sel, K + 1, dim=-1); gap = top.values[:, K - 1] - top.values[:, K]; idx = top.indices[:, :K]
        sc16 = torch.sigmoid(F.linear(x.to(torch.bfloat16), module.router.to(torch.bfloat16)).float())
        idx16 = torch.topk(sc16 + b, K, dim=-1).indices
        flip = (torch.sort(idx, -1).values != torch.sort(idx16, -1).values).any(-1)
        a = A[li]; a["n"] += x.shape[0]; a["t4"] += int((gap < 1e-4).sum()); a["t3"] += int((gap < 1e-3).sum()); a["t2"] += int((gap < 1e-2).sum())
        a["flip"] += int(flip.sum()); a["top1"] += float(sc.gather(1, idx[:, :1]).sum()); a["load"] += torch.bincount(idx.reshape(-1), minlength=E).double().cpu()
        a["gaps"].append(gap[::7].float().cpu())
        cur["any"] |= flip; cur["any3"] |= flip if li < 3 else torch.zeros_like(flip)
    return hook
hs = [mod.register_forward_pre_hook(mk(i)) for i, mod in enumerate(moes)]
t0 = time.time(); ntok = any_all = any3 = 0
with torch.no_grad():
    for i in range(0, len(rows), 8):
        x = torch.tensor(rows[i:i + 8], device="cuda"); n = x.numel()
        cur["any"] = torch.zeros(n, dtype=torch.bool, device="cuda"); cur["any3"] = torch.zeros(n, dtype=torch.bool, device="cuda")
        m(input_ids=x); ntok += n; any_all += int(cur["any"].sum()); any3 += int(cur["any3"].sum())
for h in hs: h.remove()
R = dict(ckpt=ck, cfg=cfgp, tokens=ntok, top_k=K, n_exp=E, seconds=round(time.time() - t0), layers=[])
for li, a in enumerate(A):
    g = torch.cat(a["gaps"]); ld = a["load"] / a["load"].mean()
    R["layers"].append(dict(layer=li, gap_median=round(g.median().item(), 5), tie_lt_1e4=round(a["t4"] / a["n"], 4), tie_lt_1e3=round(a["t3"] / a["n"], 4),
                            tie_lt_1e2=round(a["t2"] / a["n"], 4), flip_bf16=round(a["flip"] / a["n"], 4), top1=round(a["top1"] / a["n"], 3),
                            load_cv=round((ld.std() / ld.mean()).item(), 3)))
avg = lambda key, sl: round(sum(r[key] for r in R["layers"][sl]) / max(1, len(R["layers"][sl])), 4)
R["summary"] = dict(first3=dict(tie_lt_1e3=avg("tie_lt_1e3", slice(0, 3)), tie_lt_1e4=avg("tie_lt_1e4", slice(0, 3)), flip_bf16=avg("flip_bf16", slice(0, 3)),
                                gap_median=avg("gap_median", slice(0, 3)), top1=avg("top1", slice(0, 3))),
                    deep=dict(tie_lt_1e3=avg("tie_lt_1e3", slice(3, None)), tie_lt_1e4=avg("tie_lt_1e4", slice(3, None)), flip_bf16=avg("flip_bf16", slice(3, None)),
                              gap_median=avg("gap_median", slice(3, None)), top1=avg("top1", slice(3, None))),
                    tokens_any_layer_flipped=round(any_all / ntok, 4), tokens_flipped_in_first3=round(any3 / ntok, 4))
json.dump(R, open(out, "w"), indent=1)
print("ROUTERTIE", json.dumps(dict(ckpt=ck.split("/")[-1], tokens=ntok, **R["summary"])), flush=True)
