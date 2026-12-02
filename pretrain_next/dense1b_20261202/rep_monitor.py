#!/usr/bin/env python3
"""rep_monitor.py: repetition of base-model continuations on fixed prompts.
30 prompts (20 English, 10 Chinese), greedy decoding (the harshest setting for loops), 128 new tokens. Per continuation:
  rep    1 - distinct/total of word 4-grams (Chinese: character 8-grams)
  loop   1 if a line or sentence (>= 12 chars) occurs twice, or one 4-gram (zh 8-gram) occurs >= 4 times
Reports the mean rep and the loop rate, per language. usage: rep_monitor.py ours CKPT CFG OUT | rep_monitor.py hf HF_DIR OUT (English only)"""
import sys, json, re, collections, torch
EN = ["The theory of evolution by natural selection states that", "Photosynthesis is the process by which plants",
      "Once upon a time, in a small village by the sea, there lived an old fisherman who", "To make a good cup of tea, you should first",
      "The French Revolution began in 1789 when", "In computer science, a hash table is a data structure that",
      "The main difference between a virus and a bacterium is that", "My favourite place in the whole world is",
      "Water boils at a lower temperature on a high mountain because", "The history of the Roman Empire can be divided into",
      "When I was a child, my grandmother used to tell me", "A healthy breakfast should include", "The stock market crashed in 1929 because",
      "There are three main types of rock:", "The best way to learn a new language is", "Dear Sir or Madam,\n\nI am writing to complain about",
      "The human heart has four chambers:", "In the year 2050, cities will", "Shakespeare's play Hamlet tells the story of",
      "Recipe: Simple tomato soup\n\nIngredients:"]
ZH = ["春天来了，校园里", "长城是中国古代的军事防御工程，", "人工智能是指", "我最难忘的一件事是", "如何养成良好的学习习惯？首先，",
      "中国的四大发明是", "今天的天气非常好，我和朋友们", "水的沸点是一百摄氏度，但是在高山上", "从前有一座山，山上有一座庙，", "互联网改变了我们的生活，"]


def metrics(t, zh):
    if zh: s = re.sub(r"\s", "", t); g = [s[i:i + 8] for i in range(max(0, len(s) - 7))]
    else: w = t.split(); g = [" ".join(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    rep = 0.0 if len(g) < 5 else 1 - len(set(g)) / len(g)
    units = [u.strip() for u in re.split(r"[\n。！？.!?]", t) if len(u.strip()) >= 12]
    loop = int(any(v >= 2 for v in collections.Counter(units).values()) or any(v >= 4 for v in collections.Counter(g).values()))
    return rep, loop


def summarize(outs):
    r = {}
    for lang, zh in (("en", False), ("zh", True)):
        xs = [metrics(o, zh) for p, o, l in outs if l == lang]
        if xs: r[lang] = dict(n=len(xs), rep=round(sum(x[0] for x in xs) / len(xs), 4), loop_rate=round(sum(x[1] for x in xs) / len(xs), 3))
    return r


mode = sys.argv[1]; outs = []
if mode == "ours":
    ck, cfg, out = sys.argv[2:5]
    from lm_eval17 import build_direct
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'); m = build_direct(ck, cfg).eval()
    for lang, P in (("en", EN), ("zh", ZH)):
        for p in P:
            ids = torch.tensor([[0] + tok.encode(p, add_special_tokens=False).ids], device="cuda")
            with torch.no_grad(): o = m.generate(ids, max_new_tokens=128, do_sample=False, eos_token_id=0, pad_token_id=0)
            outs.append((p, tok.decode(o[0, ids.shape[1]:].tolist(), skip_special_tokens=True), lang))
else:
    hf, out = sys.argv[2:4]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tk = AutoTokenizer.from_pretrained(hf); m = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.bfloat16).cuda().eval()
    for p in EN:
        enc = tk(p, return_tensors="pt").to("cuda"); enc.pop("token_type_ids", None)
        with torch.no_grad(): o = m.generate(**enc, max_new_tokens=128, do_sample=False, pad_token_id=tk.eos_token_id)
        outs.append((p, tk.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True), "en"))
res = dict(summary=summarize(outs), outputs=[dict(prompt=p, output=o, lang=l) for p, o, l in outs])
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1); print("REP", json.dumps(res["summary"]))
