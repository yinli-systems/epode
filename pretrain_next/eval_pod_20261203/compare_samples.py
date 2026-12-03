#!/usr/bin/env python3
"""compare_samples.py A.json B.json OUT.md — side-by-side of the stop/rep test generations (same prompts) of two checkpoints."""
import json, sys
a, b, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
na, nb = sys.argv[1].split("step")[-1][:7].lstrip("0"), sys.argv[2].split("step")[-1][:7].lstrip("0")
def clip(s, n=420): s = s.replace("\n", " ⏎ ").strip(); return s if len(s) <= n else s[:n] + " …"
L = [f"# step {na} 与 step {nb} 生成对比（同一组提示，贪心解码；stop_rep_test.py 的样本）\n",
     "停止方式：END = 模型自己输出了结束符；max = 写到长度上限还没停。\n"]
L.append("## 一、聊天格式（user/assistant 模板）\n")
for x, y in zip(a["chat_examples"], b["chat_examples"]):
    L.append(f"### [{x['lang']}] {x['prompt']}\n")
    L.append(f"- **step {na}**（{x['stop']}，{x['n_tokens']} tok）：{clip(x['reply'])}")
    L.append(f"- **step {nb}**（{y['stop']}，{y['n_tokens']} tok）：{clip(y['reply'])}\n")
L.append("## 二、续写（纯文本，不加聊天模板）\n")
for x, y in zip(a["continuation_examples"], b["continuation_examples"]):
    L.append(f"### [{x['lang']}] {x['prompt']}\n")
    L.append(f"- **step {na}**：{clip(x['output'], 360)}")
    L.append(f"- **step {nb}**：{clip(y['output'], 360)}\n")
open(out, "w").write("\n".join(L)); print("wrote", out)
