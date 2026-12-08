#!/usr/bin/env python3
"""gen_compare_prelude.py: the same 10 English prompts continued by
Prelude-1B-Base (dense Llama, 20B English tokens) and our 1B dense continuation checkpoint. Base models: plain completion.
Decoding per prompt: greedy (deterministic) and sampling (T 0.7, top-p 0.9, same seed for both models), 100 new tokens.
usage: gen_compare_prelude.py OUR_CKPT OUR_CFG PRELUDE_DIR OUT.json"""
import sys, json, torch
ck, cfg, pdir, out = sys.argv[1:5]
from lm_eval17 import build_direct
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer
P = ["The theory of evolution by natural selection states that",
     "Photosynthesis is the process by which plants",
     "If you leave a glass of ice water on a table on a hot day, small droplets form on the outside of the glass because",
     "Once upon a time, in a small village by the sea, there lived an old fisherman who",
     "To make a good cup of tea, you should first",
     "The French Revolution began in 1789 when",
     "In computer science, a hash table is a data structure that",
     "Question: Why does the Earth have seasons?\nAnswer:",
     "The main difference between a virus and a bacterium is that",
     "Dear hiring manager,\n\nI am writing to apply for the position of"]
N = 100
res = {p: {} for p in P}
ot = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
m = build_direct(ck, cfg).eval()
for p in P:
    ids = torch.tensor([[0] + ot.encode(p, add_special_tokens=False).ids], device='cuda')
    for mode, kw in (("greedy", dict(do_sample=False)), ("sample", dict(do_sample=True, temperature=0.7, top_p=0.9))):
        torch.manual_seed(20261202)
        with torch.no_grad(): o = m.generate(ids, max_new_tokens=N, eos_token_id=0, pad_token_id=0, **kw)
        res[p][f"ours_{mode}"] = ot.decode(o[0, ids.shape[1]:].tolist(), skip_special_tokens=False)
del m; torch.cuda.empty_cache(); json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
pt = AutoTokenizer.from_pretrained(pdir); pm = AutoModelForCausalLM.from_pretrained(pdir, torch_dtype=torch.bfloat16).cuda().eval()
for p in P:
    enc = pt(p, return_tensors="pt").to("cuda"); enc.pop("token_type_ids", None)
    for mode, kw in (("greedy", dict(do_sample=False)), ("sample", dict(do_sample=True, temperature=0.7, top_p=0.9))):
        torch.manual_seed(20261202)
        with torch.no_grad(): o = pm.generate(**enc, max_new_tokens=N, pad_token_id=pt.eos_token_id, **kw)
        res[p][f"prelude_{mode}"] = pt.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1); print("GEN_DONE")
