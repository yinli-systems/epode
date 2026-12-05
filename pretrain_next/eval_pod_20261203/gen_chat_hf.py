#!/usr/bin/env python3
"""gen_chat_hf.py HF_DIR OUT_MD.
Same conversations, decoding and report as gen_chat.py, for a released Hugging Face chat model (Saga-7B-Instruct mix07): the prompt is
the model's own bundled chat template (apply_chat_template, add_generation_prompt=True); its end-of-turn token <|reserved_0|> (id 9)
and <|eot|> (0) stop generation; earlier turns are re-rendered by the template with the model's own decoded replies."""
import os, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ck, out = sys.argv[1], sys.argv[2]
EOT, USER, ASSIST, END = 0, 4, 5, 9
tok = AutoTokenizer.from_pretrained(ck, trust_remote_code=True)
t0 = time.time()
m = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
print(f"LOADED chat {ck} in {time.time() - t0:.0f} s", flush=True)

SINGLE = ["你好，今天心情不太好，能陪我聊聊吗？",
          "周末想和朋友出去玩，有什么推荐的活动？",
          "我晚上总是睡不着，怎么办？",
          "帮我想一句给妈妈的生日祝福。",
          "今天晚饭吃什么好？我冰箱里有鸡蛋、西红柿和土豆。",
          "我明天要面试，有点紧张，有什么建议吗？",
          "推荐几部适合周末在家看的电影。",
          "室友晚上总是很吵，我该怎么跟他说才不伤和气？",
          "Hi! How are you doing today?",
          "I'm planning a trip to Japan next month. Any tips?",
          "Can you suggest a quick and healthy breakfast?",
          "My best friend forgot my birthday. Should I be upset?",
          "What's a good way to start learning to cook?",
          "Write a short thank-you message for a coworker who helped me move house."]
MULTI = [["我最近想养一只宠物。", "我住的是小公寓，白天要上班。", "那养猫需要提前准备哪些东西？"],
         ["今天下班好累。", "主要是开了一整天的会。", "有什么快速放松的方法吗？"],
         ["I just moved to a new city and don't know anyone here.", "I like hiking and board games.", "How can I find people who share those hobbies?"],
         ["Can you help me plan dinner for tonight?", "I'm vegetarian and only have about 30 minutes.", "Sounds good. What do I need to buy?"]]


def gen(prompts, sample):
    L = max(len(x) for x in prompts)
    ids = torch.tensor([[EOT] * (L - len(x)) + x for x in prompts], device="cuda")
    am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in prompts], device="cuda")
    torch.manual_seed(0)
    kw = dict(do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.1) if sample else dict(do_sample=False)
    with torch.no_grad():
        o = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=320, eos_token_id=[EOT, END, USER], pad_token_id=EOT, **kw)
    res = []
    for r in o:
        g = r[L:].tolist(); how = "未停（到 320 token 上限）"
        for i, t in enumerate(g):
            if t in (EOT, END, USER):
                how = {END: "END 正常结束", EOT: "EOT 结束", USER: "自己开始写下一轮用户话"}[t]; g = g[:i]; break
        res.append((g, how))
    return res


def render(msgs):
    return list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
dec = lambda g: tok.decode(g, skip_special_tokens=False).replace("<|reserved_0|>", "").strip()
md = [f"# {os.environ.get('CHAT_TITLE', 'Saga-7B-Instruct')} 日常对话样例（{os.path.basename(ck.rstrip('/'))}）\n\n",
      "Saga 7B 做完后训练（SFT + DPO + IF-RL，mix07 融合）的正式发布版。提示用模型自带的对话模板，模型自己写回复，应以 END（<|reserved_0|>）结束。",
      "与旗舰底座、Saga 底座用同一组对话和解码，每条回复最多 320 token。\n\n",
      "- 贪心：评测用的解码方式，最容易重复\n- 采样：T=0.7、top-p 0.9、重复惩罚 1.1、种子 0\n\n"]
stats = {"greedy": [], "sample": []}
md.append("## 一、单轮\n")
P = [render([{"role": "user", "content": u}]) for u in SINGLE]
R = {mode: gen(P, mode == "sample") for mode in ("greedy", "sample")}
for i, u in enumerate(SINGLE):
    md.append(f"\n---\n\n**用户**：{u}\n")
    for mode, name in (("greedy", "贪心"), ("sample", "采样")):
        g, how = R[mode][i]; stats[mode].append(how)
        md.append(f"\n**模型（{name}，{len(g)} token，{how}）**：\n\n> " + dec(g).replace("\n", "\n> ") + "\n")
print("single done", round(time.time() - t0), flush=True)
md.append("\n## 二、多轮（模型自己的回复接回对话，再接下一句用户话）\n")
for mode, name in (("greedy", "贪心"), ("sample", "采样")):
    hist = [[] for _ in MULTI]; logs = [[] for _ in MULTI]
    for t in range(3):
        for k in range(len(MULTI)): hist[k].append({"role": "user", "content": MULTI[k][t]})
        res = gen([render(h) for h in hist], mode == "sample")
        for k, (g, how) in enumerate(res):
            r = dec(g); logs[k].append((MULTI[k][t], r, len(g), how)); stats[mode].append(how)
            hist[k].append({"role": "assistant", "content": r})
    for k in range(len(MULTI)):
        md.append(f"\n---\n\n### 对话 {k + 1}（{name}）\n")
        for u, r, n, how in logs[k]:
            md.append(f"\n**用户**：{u}\n\n**模型（{n} token，{how}）**：\n\n> " + r.replace("\n", "\n> ") + "\n")
    print(mode, "multi done", round(time.time() - t0), flush=True)
md.append("\n## 三、停止情况统计\n\n| 解码 | 回复数 | END 正常结束 | 自己写下一轮用户话 | 到上限没停 |\n|---|---:|---:|---:|---:|\n")
for mode, name in (("greedy", "贪心"), ("sample", "采样")):
    s_ = stats[mode]
    md.append(f"| {name} | {len(s_)} | {sum(x.startswith('END') for x in s_)} | {sum(x.startswith('自己') for x in s_)} | {sum(x.startswith('未停') for x in s_)} |\n")
md.append(f"\n（用时 {time.time() - t0:.0f} 秒）\n")
open(out, "w").write("".join(md)); print("CHAT_DONE", out, flush=True)
