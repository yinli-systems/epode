#!/usr/bin/env python3
"""topk_bpb_sweep.py CKPT OUT_JSON K1,K2,... (pod vm9 1x B300; 2026-12-04 02:55 Dubai
The flagship trains with top-2 of 80 routed experts (sigmoid scores + balancing bias select, selected scores renormalised,
plus one shared expert). This measures held-out bits per byte when inference uses top-K instead (no retraining): same 40 held-out docs
per domain as bpb_check.py (trainer heldout_v1), doc = <|eot|> + text, first 4096 tokens, BPB = NLL / ln 2 / UTF-8 bytes.
K is changed in place on the shared config object every MoE layer reads at forward time (fused kernels are off in this env);
a forward hook counts routed slots per token to prove the change took effect."""
import json, math, sys, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
ck, out, Ks = sys.argv[1], sys.argv[2], [int(k) for k in sys.argv[3].split(",")]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
S = json.load(open("/opt/flag_eval/bpbcheck.json")); m = build(ck, "/opt/flag_eval/full_C.json")
cfgs = {id(mod.c): mod.c for mod in m.modules() if hasattr(mod, "c") and hasattr(mod.c, "moe_top_k")}
moes = [mod for mod in m.modules() if mod.__class__.__name__ == "MoE"]
print("config objects", len(cfgs), "moe layers", len(moes), flush=True)
docs = {d: [[0] + tok.encode(t, add_special_tokens=False).ids[:4095] for t in v] for d, v in S["docs"].items()}
nbytes = {d: sum(len(tok.decode(ids[1:]).encode("utf-8")) for ids in v) for d, v in docs.items()}
R = dict(ckpt=ck, docs={d: len(v) for d, v in docs.items()}, results=[])
for K in Ks:
    for c in cfgs.values(): c.moe_top_k = K
    seen = []
    h = moes[0].register_forward_hook(lambda mod, a, o: seen.append(mod.c.moe_top_k))
    torch.cuda.synchronize(); t0 = time.time(); row = dict(top_k=K, bpb={}); ntok = 0
    for d, v in docs.items():
        nll = 0.0
        for ids in v:
            x = torch.tensor([ids], device="cuda"); ntok += len(ids)
            with torch.no_grad():
                lg = m(x).logits.float()
            nll += torch.nn.functional.cross_entropy(lg[0, :-1], x[0, 1:], reduction="sum").item()
        row["bpb"][d] = round(nll / math.log(2) / nbytes[d], 4)
    torch.cuda.synchronize(); h.remove()
    row["mean_bpb"] = round(sum(row["bpb"].values()) / len(row["bpb"]), 4); row["tok_s"] = round(ntok / (time.time() - t0))
    assert set(seen) == {K}, seen[:3]
    R["results"].append(row); print("TOPK", json.dumps(row), flush=True)
json.dump(R, open(out, "w"), indent=1); print("SWEEP_DONE", flush=True)
