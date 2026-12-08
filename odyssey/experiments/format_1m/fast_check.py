#!/usr/bin/env python3
"""fast_check.py CKPT OUT_JSON.
One half of the fast-path gate: run it once with the torch path (EPODE_MODEL_DIR unset, fused flags 0) and once with the np2 fast path
(EPODE_MODEL_DIR=/opt/flag_eval/model_np2 + Triton flags 1); eval_fast.sh compares the two JSONs. Records, on 32 fresh_bpb_v1 documents
(first 1024 tokens): per-document NLL sum and the argmax token at every position; and the greedy 48-token continuation of 12 prompts
(through model.generate, i.e. FAST_GEN / FUSED_STEP on the fast path). Prints timing."""
import glob, json, math, os, sys, time, torch
sys.path.insert(0, "/opt/flag_eval")
from flag_eval_build import build
from tokenizers import Tokenizer
ck, out = sys.argv[1:3]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
docs = []
for f in sorted(glob.glob("/opt/flag_eval/fresh_bpb_v1/*.jsonl")):
    for i, l in enumerate(open(f)):
        if i >= 6: break
        docs.append(json.loads(l)["text"])
docs = docs[:32]
t0 = time.time(); m = build(ck, "/opt/flag_eval/full_C.json"); tl = time.time() - t0
R = dict(path=os.environ.get("EPODE_MODEL_DIR", "torch"), load_s=round(tl, 1), nll=[], top1=[], gen=[])
t0 = time.time()
with torch.no_grad():
    for d in docs:
        ids = [0] + tok.encode(d, add_special_tokens=False).ids[:1023]
        x = torch.tensor([ids], device="cuda"); lg = m(x).logits[0, :-1].float()
        R["nll"].append(float(torch.nn.functional.cross_entropy(lg, x[0, 1:], reduction="sum")))
        R["top1"].append(lg.argmax(-1).tolist())
    R["fwd_s"] = round(time.time() - t0, 2); t0 = time.time()
    for d in docs[:12]:
        ids = [0] + tok.encode(d, add_special_tokens=False).ids[:200]
        x = torch.tensor([ids], device="cuda")
        o = m.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=48, do_sample=False, pad_token_id=0)
        R["gen"].append(o[0, len(ids):].tolist())
    R["gen_s"] = round(time.time() - t0, 2)
json.dump(R, open(out, "w")); print("FASTCHECK", json.dumps({k: v for k, v in R.items() if k not in ("nll", "top1", "gen")}), flush=True)
