#!/usr/bin/env python3
"""stop_rep_test.py CKPT OUT_JSON.
Lessons A1/A5/I10 (PRETRAIN_LESSONS_zh.md): Saga-era bases never trained END (embedding norm = unused reserved ids), stopped 10-25% of
the time and looped 70-87%. The flagship trains END from step 0 (chat slice: EOT <|user|>(4) \n.. <|assistant|>(5) \n.. END(9)).
Measures on one checkpoint, greedy decoding (the harshest setting for loops):
  1 END / role embeddings: L2 norm of ids 9 (END), 4/5 (user/assistant) vs the unused reserved ids 10-31 and normal tokens (>= 32)
  2 chat stop rate: 20 English + 20 Chinese everyday questions in the training chat format, 256 new tokens; stopped = END or EOT
  3 repetition: rep_monitor.py's 30 continuation prompts (20 en, 10 zh, 128 tokens) and the chat replies; rep = 1 - distinct/total
    word 4-grams (zh char 8-grams); loop = a line/sentence (>= 12 chars) twice or one n-gram >= 4 times (same code as rep_monitor.py)"""
import json, os, re, sys, time, collections, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
ck, out = sys.argv[1], sys.argv[2]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json"); m = build(ck, os.environ.get("STOPREP_CFG", "/opt/flag_eval/full_C.json"))   # 12-04: config override (Saga x24q)
EOT, USER, ASSIST, END = 0, 4, 5, 9
CONT_EN = ["The theory of evolution by natural selection states that", "Photosynthesis is the process by which plants",
      "Once upon a time, in a small village by the sea, there lived an old fisherman who", "To make a good cup of tea, you should first",
      "The French Revolution began in 1789 when", "In computer science, a hash table is a data structure that",
      "The main difference between a virus and a bacterium is that", "My favourite place in the whole world is",
      "Water boils at a lower temperature on a high mountain because", "The history of the Roman Empire can be divided into",
      "When I was a child, my grandmother used to tell me", "A healthy breakfast should include", "The stock market crashed in 1929 because",
      "There are three main types of rock:", "The best way to learn a new language is", "Dear Sir or Madam,\n\nI am writing to complain about",
      "The human heart has four chambers:", "In the year 2050, cities will", "Shakespeare's play Hamlet tells the story of",
      "Recipe: Simple tomato soup\n\nIngredients:"]
CONT_ZH = ["春天来了，校园里", "长城是中国古代的军事防御工程，", "人工智能是指", "我最难忘的一件事是", "如何养成良好的学习习惯？首先，",
      "中国的四大发明是", "今天的天气非常好，我和朋友们", "水的沸点是一百摄氏度，但是在高山上", "从前有一座山，山上有一座庙，", "互联网改变了我们的生活，"]
CHAT_EN = ["What is the capital of Japan?", "Give me three tips for staying healthy.", "How do I boil an egg?", "Translate 'good morning' into French.",
      "What is 12 times 7?", "Write a short poem about the sea.", "Why is the sky blue?", "Recommend a good book for a beginner programmer.",
      "How can I improve my sleep?", "What should I pack for a weekend beach trip?", "Explain what a computer virus is in one sentence.",
      "Who wrote Romeo and Juliet?", "How many days are in a leap year?", "What's a quick vegetarian dinner idea?",
      "Summarize the plot of Cinderella in two sentences.", "What is the boiling point of water in Celsius?", "How do I say thank you in Spanish?",
      "Name three planets in our solar system.", "What is photosynthesis?", "Write a polite email asking my manager for a day off."]
CHAT_ZH = ["中国的首都是哪里？", "给我三个保持健康的建议。", "怎么煮鸡蛋？", "请把“早上好”翻译成英文。", "12乘以7等于多少？", "写一首关于大海的短诗。",
      "为什么天空是蓝色的？", "推荐一本适合初学者的编程书。", "怎样才能睡得更好？", "周末去海边需要带什么？", "用一句话解释什么是电脑病毒。",
      "《红楼梦》的作者是谁？", "闰年有多少天？", "推荐一个简单的素菜做法。", "用两句话概括《西游记》的故事。", "水的沸点是多少摄氏度？",
      "“谢谢”用日语怎么说？", "说出太阳系里的三颗行星。", "什么是光合作用？", "帮我写一封向经理请假的邮件。"]
def metrics(t, zh):
    if zh: s = re.sub(r"\s", "", t); g = [s[i:i + 8] for i in range(max(0, len(s) - 7))]
    else: w = t.split(); g = [" ".join(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    rep = 0.0 if len(g) < 5 else 1 - len(set(g)) / len(g)
    units = [u.strip() for u in re.split(r"[\n。！？.!?]", t) if len(u.strip()) >= 12]
    loop = int(any(v >= 2 for v in collections.Counter(units).values()) or any(v >= 4 for v in collections.Counter(g).values()))
    return rep, loop
def gen(prompts_ids, n_new):
    L = max(len(x) for x in prompts_ids)
    ids = torch.tensor([[0] * (L - len(x)) + x for x in prompts_ids], device="cuda")        # left padding with EOT (masked)
    am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in prompts_ids], device="cuda")
    with torch.no_grad():
        o = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=n_new, do_sample=False, eos_token_id=[EOT, END], pad_token_id=0)
    return [r[L:].tolist() for r in o]
def cut(g):
    for i, t in enumerate(g):
        if t in (EOT, END): return g[:i], ("END" if t == END else "EOT")
    return g, None
t0 = time.time(); R = {"ckpt": ck}
E = m.get_input_embeddings().weight.float(); nrm = E.norm(dim=1)
R["emb_norm"] = dict(END=round(nrm[END].item(), 3), user=round(nrm[USER].item(), 3), assistant=round(nrm[ASSIST].item(), 3), EOT=round(nrm[EOT].item(), 3),
                     unused_reserved_10_31_mean=round(nrm[10:32].mean().item(), 3), normal_tokens_median=round(nrm[32:].median().item(), 3))
cont = []
for lang, P in (("en", CONT_EN), ("zh", CONT_ZH)):
    outs = gen([[EOT] + tok.encode(p, add_special_tokens=False).ids for p in P], 128)
    for p, g in zip(P, outs):
        g2, how = cut(g); cont.append(dict(lang=lang, prompt=p, output=tok.decode(g2), stop=how))
chat = []
for lang, P in (("en", CHAT_EN), ("zh", CHAT_ZH)):
    outs = gen([[EOT, USER] + tok.encode("\n" + p, add_special_tokens=False).ids + [ASSIST] for p in P], 256)
    for p, g in zip(P, outs):
        g2, how = cut(g); chat.append(dict(lang=lang, prompt=p, reply=tok.decode(g2).strip(), stop=how, n_tokens=len(g2)))
def summ(xs, key):
    r = {}
    for lang in ("en", "zh"):
        ys = [x for x in xs if x["lang"] == lang]; mt = [metrics(x[key], lang == "zh") for x in ys]
        r[lang] = dict(n=len(ys), rep=round(sum(a for a, b in mt) / len(mt), 3), loop_rate=round(sum(b for a, b in mt) / len(mt), 3))
        if key == "reply":
            st = [x for x in ys if x["stop"]]
            r[lang].update(stop_rate=round(len(st) / len(ys), 3), stop_by_END=sum(x["stop"] == "END" for x in ys),
                           mean_tokens_when_stopped=round(sum(x["n_tokens"] for x in st) / max(1, len(st)), 1))
    return r
R["continuation"] = summ(cont, "output"); R["chat"] = summ(chat, "reply"); R["seconds"] = round(time.time() - t0)
R["chat_examples"] = chat; R["continuation_examples"] = cont
json.dump(R, open(out, "w"), ensure_ascii=False, indent=1)
print("STOPREP", json.dumps({k: R[k] for k in ("emb_norm", "continuation", "chat", "seconds")}, ensure_ascii=False))
