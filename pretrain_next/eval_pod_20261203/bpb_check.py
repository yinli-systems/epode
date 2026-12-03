#!/usr/bin/env python3
"""bpb_check.py (EVAL pod; 2026-12-03 05:35Z): bits per byte of the HF port (flag_eval.build) on the trainer's held-out docs, per domain,
next to the trainer's own val BPB at the same step. Doc = <|eot|> + text (as in training), first 4096 tokens; BPB = sum NLL / ln2 / UTF-8 bytes
of the scored text. A port bug (wrong attention / RoPE / gating) shows up as a large gap; small gaps come from windowing differences.
usage: bpb_check.py CKPT"""
import json, math, sys, torch
sys.argv = [sys.argv[0], sys.argv[1], "/opt/flag_eval/full_C.json", "/dev/null", "none", "0"]
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from transformers import PreTrainedTokenizerFast
tok = PreTrainedTokenizerFast(tokenizer_file="/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json", bos_token="<|eot|>", eos_token="<|eot|>", pad_token="<|eot|>")
S = json.load(open("/opt/flag_eval/bpbcheck.json")); m = build(sys.argv[1], "/opt/flag_eval/full_C.json")
for d, docs in S["docs"].items():
    nll = nbytes = 0.0
    for t in docs:
        ids = [0] + tok.encode(t, add_special_tokens=False)[:4095]
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            lg = m(x).logits.float()
        l = torch.nn.functional.cross_entropy(lg[0, :-1], x[0, 1:], reduction="sum").item()
        nll += l; nbytes += len(tok.decode(ids[1:]).encode("utf-8"))
    print(f"BPBCHECK {d}: hf_port {nll / math.log(2) / nbytes:.3f}  trainer {S['trainer_bpb_step1000'][d]:.3f}", flush=True)
print("BPBCHECK_DONE")
