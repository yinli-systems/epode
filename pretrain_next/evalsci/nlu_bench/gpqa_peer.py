#!/usr/bin/env python3
"""GPQA-Diamond for any HF base model with eval_frontier18's OWN protocol (198 q, 5-shot MMLU-Pro exemplars, option shuffle
Random(1000+i), letter scored from one forward) - same as Saga 7B base's 33.33. Only the LM wrapper is generic (HF tokenizer,
BOS per tokenizer, left padding). usage: gpqa_peer.py NAME MODEL_DIR OUT_JSON [--attn eager]"""
import sys, types, json, random, argparse, torch
torch.backends.cuda.enable_cudnn_sdp(False)
sys.path.insert(0, "/opt/keyframe-v12-20261106"); sys.path.insert(0, "/opt/keyframe-v12-20261106/hf17")
sys.modules.setdefault("lm_eval17", types.SimpleNamespace(build_direct=None))
import eval_frontier18 as E
from transformers import AutoModelForCausalLM, AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--attn", default=None); a = ap.parse_args()
class HFLM(E.LM):
    def __init__(s, path, attn):
        s.torch = torch; s.batch = 1          # batch 1: no left padding, so position ids are exact for every model
        s.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        s.bos = s.tok.pad_token_id if s.tok.pad_token_id is not None else s.tok.eos_token_id      # used only as the left-pad id
        kw = dict(attn_implementation=attn) if attn else {}
        s.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, trust_remote_code=True, **kw).cuda().eval()
    def ids(s, text):
        return s.tok(text, add_special_tokens=True)["input_ids"]                                  # BOS as the tokenizer defines it
lm = HFLM(a.model, a.attn)
res = E.t_gpqa(lm, E.SIZES["small"], {}, False, random.Random(18))
json.dump(res, open(a.out, "w"), indent=1, default=str)
print("GPQA_PEER", a.name, json.dumps(res.get("full", res), default=str)[:200])
