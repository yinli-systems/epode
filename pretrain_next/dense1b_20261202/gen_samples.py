#!/usr/bin/env python3
"""Text continuations from the final 1B dense base checkpoint (base model: completion, not chat). usage: gen_samples.py CKPT CFG OUT"""
import sys, json, time, torch
ck, cfg, out = sys.argv[1:4]
from lm_eval17 import build_direct
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
m = build_direct(ck, cfg).eval()
P = [
 ("en_story", "Once upon a time, in a small village at the edge of a forest,"),
 ("en_science", "Photosynthesis is the process by which plants"),
 ("en_history", "The Industrial Revolution began in Britain in the late 18th century because"),
 ("zh_essay", "春天来了，校园里"),
 ("zh_knowledge", "长城是中国古代的军事防御工程，"),
 ("zh_explain", "人工智能是指"),
 ("code_py", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
 ("code_sort", "# Python: quicksort implementation\ndef quicksort(arr):\n"),
 ("math", "Question: A store sells pencils at 3 dollars each. Tom buys 7 pencils and pays with a 50 dollar bill. How much change does he get?\nAnswer:"),
 ("math_zh", "题目：小明有 12 个苹果，给了小红 5 个，又买了 8 个。小明现在有多少个苹果？\n解答："),
]
res = []
torch.manual_seed(20261202)
for name, p in P:
    ids = torch.tensor([[0] + tok.encode(p, add_special_tokens=False).ids], device='cuda')
    for mode, kw in (("greedy", dict(do_sample=False)), ("sample", dict(do_sample=True, temperature=0.7, top_p=0.9))):
        with torch.no_grad():
            o = m.generate(ids, max_new_tokens=160, eos_token_id=0, pad_token_id=0, repetition_penalty=1.0, **kw)
        text = tok.decode(o[0, ids.shape[1]:].tolist(), skip_special_tokens=False)
        res.append(dict(name=name, mode=mode, prompt=p, output=text))
        print(f"=== {name} [{mode}]\nPROMPT: {p}\nOUTPUT: {text}\n", flush=True)
json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1)
print('GEN_DONE')
