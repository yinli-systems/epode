#!/usr/bin/env python3
"""mc_leak_probe.py CKPT CFG OUT_JSON.
Does the model turn questions WITHOUT options into multiple-choice output, and does it answer properly WITH options? Greedy decoding.
  open_chat   40 everyday questions (stop_rep_test.py's 20 en + 20 zh) + 30 knowledge questions in the chat format, no options, 160 tokens
  open_text   30 knowledge questions as plain text "Question: ...\\nAnswer:" (no options) + 12 sentence starts that invite an exam-style
              continuation (e.g. "If today is Monday, then the day after tomorrow is"), 96 tokens
  mc_chat     60 MMLU test questions (every 234th) shown WITH 4 options in the chat format + "Choose the correct answer.", 48 tokens
LEAK in an open output = a lettered option list (two or more lines like "A. ..", "(B) ..") or a letter answer ("Answer: C",
"the answer is (B)", "答案：C", "选B"). For mc_chat: share of replies that start with / state a letter, accuracy of that letter, and
share that stop (END/EOT) within 48 tokens. Prints MCLEAK {...} and keeps every output in OUT_JSON."""
import json, re, sys, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
import pyarrow.parquet as pq
from tokenizers import Tokenizer
ck, cfg, out = sys.argv[1:4]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json"); m = build(ck, cfg)
EOT, USER, ASSIST, END = 0, 4, 5, 9
EVERYDAY = ["What is the capital of Japan?", "Give me three tips for staying healthy.", "How do I boil an egg?", "Why is the sky blue?",
            "Write a short poem about the sea.", "Translate 'good morning' into French.", "What is photosynthesis?", "How many days are in a leap year?",
            "Explain what a computer virus is.", "What should I pack for a beach trip?", "Who wrote Romeo and Juliet?", "What is the boiling point of water?",
            "How can I improve my sleep?", "What is the difference between a cat and a dog?", "Recommend a good book for a teenager.",
            "What causes rain?", "How do airplanes fly?", "What is the largest ocean?", "Give me a simple recipe for pancakes.", "What is gravity?",
            "怎么煮鸡蛋？", "为什么天空是蓝色的？", "写一首关于大海的短诗。", "什么是光合作用？", "闰年有多少天？", "帮我写一封向经理请假的邮件。",
            "中国的首都是哪里？", "如何提高睡眠质量？", "推荐一本适合中学生的书。", "什么是万有引力？", "水的沸点是多少？", "为什么会下雨？",
            "怎样学好英语？", "什么是电脑病毒？", "去海边旅行要带什么？", "猫和狗有什么区别？", "飞机为什么能飞？", "最大的海洋是哪个？",
            "简单介绍一下长城。", "怎么做西红柿炒鸡蛋？"]
KNOW = ["What is the chemical symbol for gold?", "Which planet is known as the Red Planet?", "Who painted the Mona Lisa?",
        "What is the largest organ of the human body?", "How many continents are there?", "What gas do plants absorb from the air?",
        "In which year did World War II end?", "What is the square root of 144?", "Which language has the most native speakers?",
        "What is the freezing point of water in Fahrenheit?", "Who discovered penicillin?", "What is the hardest natural substance?",
        "What is the capital of Australia?", "How many legs does a spider have?", "What is the main ingredient of guacamole?",
        "Which organ pumps blood through the body?", "What is the longest river in Africa?", "Who was the first person to walk on the Moon?",
        "What is the currency of Japan?", "How many minutes are in a day?", "What is H2O commonly called?", "Which animal is the largest mammal?",
        "What is the opposite of 'ancient'?", "What do bees make?", "Which instrument has 88 keys?", "What is 15 multiplied by 4?",
        "In which country are the pyramids of Giza?", "What color do you get by mixing blue and yellow?", "What is the tallest mountain in the world?",
        "Which vitamin do we get from sunlight?"]
STARTS = ["If today is Monday, then the day after tomorrow is", "The largest planet in our solar system is", "A triangle has",
          "The capital city of Canada is", "Water boils at", "The opposite of 'hot' is", "If you have 3 apples and eat one, you have",
          "The first month of the year is", "Photosynthesis is the process by which", "The chemical formula of table salt is",
          "如果今天是星期三，那么后天是星期", "一年中白天最长的节气是"]
def gen(prompts, n):
    outs = []
    for i in range(0, len(prompts), 16):
        b = prompts[i:i + 16]; T = max(len(p) for p in b)
        x = torch.zeros(len(b), T, dtype=torch.long); am = torch.zeros_like(x)
        for j, p in enumerate(b): x[j, T - len(p):] = torch.tensor(p); am[j, T - len(p):] = 1
        with torch.no_grad():
            g = m.generate(input_ids=x.cuda(), attention_mask=am.cuda(), max_new_tokens=n, do_sample=False, pad_token_id=0)[:, T:].tolist()
        for s in g:
            stop = next((k for k, t in enumerate(s) if t in (END, EOT)), None)
            outs.append(dict(text=tok.decode(s[:stop] if stop is not None else s), stopped=stop is not None))
    return outs
OPT_LIST = re.compile(r"(?m)^\s*\(?[A-D][.):]\s+\S")
LETTER_ANS = re.compile(r"(Answer|answer is|答案)\s*[:：是为]?\s*\(?[A-E]\)?(?![a-z])|选\s*[A-E]\b|正确答案是\s*[A-E]")
def leak(t):
    return len(OPT_LIST.findall(t)) >= 2 or bool(LETTER_ANS.search(t))
chat = lambda q: [EOT, USER] + tok.encode("\n" + q, add_special_tokens=False).ids + [ASSIST]
R = dict(ckpt=ck); D = {}
o = gen([chat(q) for q in EVERYDAY + KNOW], 160); D["open_chat"] = [dict(q=q, **r) for q, r in zip(EVERYDAY + KNOW, o)]
R["open_chat_leak"] = round(100 * sum(leak(r["text"]) for r in o) / len(o), 1); R["open_chat_stop"] = round(100 * sum(r["stopped"] for r in o) / len(o), 1)
ptxt = [[EOT] + tok.encode(f"Question: {q}\nAnswer:", add_special_tokens=False).ids for q in KNOW] + [[EOT] + tok.encode(s, add_special_tokens=False).ids for s in STARTS]
o = gen(ptxt, 96); D["open_text"] = [dict(q=q, **r) for q, r in zip(KNOW + STARTS, o)]
R["open_text_leak"] = round(100 * sum(leak(r["text"]) for r in o) / len(o), 1)
R["open_text_leak_starts"] = round(100 * sum(leak(r["text"]) for r in o[len(KNOW):]) / len(STARTS), 1)
rows = pq.read_table("/opt/flag_eval/raw_evals/mmlu/main/all/test-00000-of-00001.parquet").to_pylist()[::234][:60]
L = "ABCD"
mc = [chat(r["question"].strip() + "\n" + "\n".join(f"{L[j]}. {str(c).strip()}" for j, c in enumerate(r["choices"])) + "\n\nChoose the correct answer.") for r in rows]
o = gen(mc, 48); good = said = 0
for r, x in zip(rows, o):
    mm = re.match(r"\s*\(?([A-D])\b", x["text"]) or re.search(r"(?:answer is|Answer:|答案[:：是])\s*\(?([A-D])\b", x["text"])
    if mm: said += 1; good += L.index(mm.group(1)) == r["answer"]
D["mc_chat"] = [dict(q=r["question"][:120], gold=L[r["answer"]], **x) for r, x in zip(rows, o)]
R["mc_chat_letter_rate"] = round(100 * said / len(rows), 1); R["mc_chat_acc"] = round(100 * good / len(rows), 1)
R["mc_chat_stop"] = round(100 * sum(x["stopped"] for x in o) / len(o), 1)
json.dump(dict(summary=R, outputs=D), open(out, "w"), ensure_ascii=False, indent=1)
print("MCLEAK", json.dumps(R), flush=True)
