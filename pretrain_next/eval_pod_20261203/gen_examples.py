#!/usr/bin/env python3
"""gen_examples.py CKPT OUT_MD.
Everyday continuations from a flagship base checkpoint (pretraining only, no instruction tuning): plain text prompts in Chinese and English,
each started after <|eot|> as in training. Two decodes per prompt: greedy (what the evals see) and sampling (T=0.7, top-p 0.9,
repetition penalty 1.1, seed 0). Stops at <|eot|> / END or after 120 new tokens."""
import sys, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from transformers import PreTrainedTokenizerFast
ck, out = sys.argv[1], sys.argv[2]
tok = PreTrainedTokenizerFast(tokenizer_file="/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json", bos_token="<|eot|>", eos_token="<|eot|>", pad_token="<|eot|>")
m = build(ck, "/opt/flag_eval/full_C.json")
P = ["今天天气很好，我和朋友一起去",
     "番茄炒蛋的做法：\n1.",
     "问：感冒了应该怎么办？\n答：",
     "我最喜欢的季节是秋天，因为",
     "北京是中国的首都，",
     "小明有3个苹果，妈妈又给了他5个，他现在一共有",
     "My favorite way to spend a Sunday morning is",
     "Here is a simple recipe for pancakes:\n1.",
     "Q: What should I do if I can't fall asleep at night?\nA:",
     "Dear Sarah,\nThank you so much for",
     "The capital of France is",
     "def is_prime(n):\n    \"\"\"Return True if n is a prime number.\"\"\"\n"]
L = [f"# 旗舰 base 模型日常续写样例（{ck.split('/')[-1]}）\n",
     "只做过预训练，没做指令微调，所以这是**续写**而不是对话。每个提示两种解码：贪心（评测用的方式）和采样（T=0.7, top-p 0.9）。\n"]
t0 = time.time()
for p in P:
    ids = torch.tensor([[0] + tok.encode(p, add_special_tokens=False)], device="cuda")
    res = {}
    for mode in ("greedy", "sample"):
        torch.manual_seed(0)
        kw = dict(do_sample=False) if mode == "greedy" else dict(do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.1)
        with torch.no_grad():
            o = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=120, eos_token_id=[0, 9], pad_token_id=0, **kw)
        res[mode] = tok.decode(o[0, ids.size(1):].tolist(), skip_special_tokens=False).replace("<|eot|>", "").replace("<|reserved_0|>", "⏹")
    L.append(f"\n---\n\n**提示**：`{p}`\n\n- 贪心：{p}**{res['greedy'].strip()}**\n- 采样：{p}**{res['sample'].strip()}**\n")
    print("done", repr(p[:20]), flush=True)
L.append(f"\n（{len(P)} 个提示，用时 {time.time() - t0:.0f} 秒）\n")
open(out, "w").write("".join(L)); print("GEN_DONE", out)
