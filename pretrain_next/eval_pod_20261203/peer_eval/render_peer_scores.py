#!/usr/bin/env python3
"""render_peer_scores.py ROWS_JSONL OUT_MD "UPDATED"  (local; 2026-12-05 22:45 Dubai). Renders PEER_SCORES_zh.md from peer_table.py
rows (one JSON per model, pulled from the peer-eval pod) plus the flagship's latest numbers (FLAG below, same task files on the B300).
Released models go in the main tables sorted by avg8; the EMO paper's intermediate checkpoints (130B, pre-anneal) get their own table."""
import json, sys
rows_p, out, updated = sys.argv[1], sys.argv[2], sys.argv[3]
META = {  # repo id -> (display name, total B / active B)
    "arcee-ai__Trinity-Mini-Base": ("Trinity-Mini", "26/3"), "baidu__ERNIE-4.5-21B-A3B-Base-PT": ("ERNIE-4.5-21B", "21.8/3"),
    "inclusionAI__Ling-lite-base-1.5": ("Ling-lite-1.5", "16.8/2.75"), "Qwen__Qwen3-30B-A3B-Base": ("Qwen3-30B-A3B", "30.5/3.3"),
    "openbmb__MiniCPM5-15B-A2.5B-Base": ("MiniCPM5-15B", "15/2.5"), "moonshotai__Moonlight-16B-A3B": ("Moonlight-16B", "16/3"),
    "AIDC-AI__Marco-Mini-Base": ("Marco-Mini", "17.4/0.9"), "inclusionAI__Ling-mini-base-2.0": ("Ling-mini-2.0", "16.3/1.4"),
    "kakaocorp__kanana-1.5-15.7b-a3b-base": ("kanana-1.5", "15.7/3"), "inclusionAI__Ling-lite-base": ("Ling-lite（旧版）", "16.8/2.75"),
    "deepseek-ai__DeepSeek-V2-Lite": ("DeepSeek-V2-Lite", "15.7/2.4"), "allenai__StdMoE_1b14b_1T": ("StdMoE-14B（EMO 论文基线）", "14/1"),
    "jetmoe__jetmoe-8b": ("JetMoE-8B", "8/2.2"), "allenai__OLMoE-1B-7B-0924": ("OLMoE-1B-7B", "6.9/1.3"),
    "deepseek-ai__deepseek-moe-16b-base": ("deepseek-moe-16b", "16.4/2.8"), "Qwen__Qwen1.5-MoE-A2.7B": ("Qwen1.5-MoE", "14.3/2.7"),
    "allenai__Emo_1b14b_1T": ("EMO-14B", "14/1"), "openbmb__MiniCPM-MoE-8x2B": ("MiniCPM-MoE-8x2B", "13.6/4")}
SERIES = [("allenai__StdMoE_1b14b_130B", "StdMoE 130B tokens（未退火）"), ("allenai__StdMoE_1b14b_1T_Preanneal", "StdMoE 1T 退火前"),
          ("allenai__StdMoE_1b14b_1T", "StdMoE 1T 退火后（+50B 中期训练）"), ("allenai__Emo_1b14b_1T", "EMO 1T 退火后")]
FLAG = dict(name="**旗舰 11000 步（约 46B tokens）**", size="**15.1/1.87**", avg8=62.2, mmlu=32.2, mmlu_cloze=36.9, cmmlu=26.8, cmmlu_cloze=40.0,
            gsm8k=25.2, he=20.7, mbpp=21.4, epc_e=32.0, epc_m=20.0, bbh_fs=29.4, bbh_cot=26.2, agi_logic=21.8, anli=32.7, mmlupro=12.9,
            gpqa_d5=26.8, sgpqa5=11.9, blimp=82.0, lambada=54.9, paloma=1.013, main_v2=0.633, fresh=0.780, ref_math=1.173, ref_code=0.370)
rows = {r["model"]: r for r in map(json.loads, open(rows_p))}
CORE = [("avg8", "avg8"), ("mmlu", "MMLU"), ("mmlu_cloze", "MMLU完形"), ("cmmlu", "CMMLU"), ("cmmlu_cloze", "CMMLU完形"), ("gsm8k", "GSM8K"),
        ("he", "HumanEval"), ("mbpp", "MBPP"), ("epc_e", "EpodeCode易"), ("epc_m", "EpodeCode中")]
REASON = [("bbh_fs", "BBH"), ("bbh_cot", "BBH-CoT"), ("agi_logic", "AGIEval"), ("anli", "ANLI"), ("mmlupro", "MMLU-Pro"), ("gpqa_d5", "GPQA-D"),
          ("sgpqa5", "SuperGPQA"), ("blimp", "BLiMP"), ("lambada", "LAMBADA")]
BPB = [("paloma", "Paloma"), ("main_v2", "main_v2"), ("fresh", "新文本"), ("ref_math", "数学参考答案"), ("ref_code", "代码参考答案")]
def fmt(m, k, v):
    if v is None: return "—"
    if k == "mbpp" and "ERNIE" in m: return f"{v:.1f}（异常，待查）"
    return f"{v:.3f}" if k in dict(BPB) else f"{v:.1f}"
def table(cols, keys, extra_rows):
    L = ["| 模型 | 总/激活（B） | " + " | ".join(n for _, n in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for m in keys:
        name, size = META[m]; r = rows.get(m, {})
        L.append(f"| {name} | {size} | " + " | ".join(fmt(m, k, r.get(k)) for k, _ in cols) + " |")
    for name, size, r in extra_rows:
        L.append(f"| {name} | {size} | " + " | ".join("**" + fmt('', k, r.get(k)) + "**" if r.get(k) is not None else "—" for k, _ in cols) + " |")
    return "\n".join(L)
keys = sorted([m for m in META if m in rows and rows[m].get("avg8") is not None], key=lambda m: -rows[m]["avg8"])
flag_row = [(FLAG["name"], FLAG["size"], FLAG)]
md = [f"# 同档 MoE 基座实测分数（同档评测 pod 的 B300，与评测 pod 同一套任务文件；持续更新）\n",
      f"更新：{updated}。旗舰 = 11000 步。按 avg8 排序；'—' = 没有分数（见文末）。GSM8K 为 flexible-extract；AGIEval 为 acc；GPQA-D、SuperGPQA 为 5-shot 字母题"
      "（GPQA 机会 25%，SuperGPQA 约 10%）。BPB 越低越好。\n",
      "\n### 核心\n", table(CORE, keys, flag_row),
      "\n\n### 推理 / 难题 / 语言\n", table(REASON, keys, flag_row),
      "\n\n### BPB（越低越好）\n", table(BPB, [m for m in keys if rows[m].get("fresh") is not None], flag_row),
      "\n\n### EMO 论文的检查点序列（AllenAI，14B 总 / 1B 激活，同一套 OLMoE 数据）\n\n"
      "130B → 1T（退火前）→ 1T 退火后是同一个标准 MoE 训练的三个点；EMO 1T 是同样设置、按文档约束专家池训练的版本。\n\n"]
cols = CORE[:8] + [("bbh_fs", "BBH"), ("mmlupro", "MMLU-Pro"), ("lambada", "LAMBADA"), ("fresh", "新文本 BPB")]
L = ["| 检查点 | " + " | ".join(n for _, n in cols) + " |", "|---|" + "---|" * len(cols)]
for m, name in SERIES:
    L.append(f"| {name} | " + " | ".join(fmt(m, k, rows.get(m, {}).get(k)) for k, _ in cols) + " |")
L.append(f"| {FLAG['name']} | " + " | ".join(fmt('', k, FLAG.get(k)) for k, _ in cols) + " |")
md.append("\n".join(L))
md.append("\n\n## 说明\n"
          "- EMO 系列（4 个检查点）用 vLLM 每夜版的 Transformers 后端 + Triton 融合 MoE 跑（HF 路径每秒只有 7–10 条）。数值和 HF 参考对过：平均对数概率差 ≤0.013。"
          "transformers 5 加载这些模型时分词器没用 tokenizer.json（代码/换行切法和训练时不同），已改成直接读 tokenizer.json 后才出分。\n"
          "- 分词审计（2026-12-05）：所有同档模型在 transformers 5.22 / 5.25 下和标准分词一致；MiniCPM-MoE、JetMoE 只在\"整段以空格开头\"时不同，不影响 lm-eval 分数。\n"
          "- Ling-mini-2.0：vLLM 上数值不对，改用 HF（transformers 4.57）；它的远程代码在生成类任务（GSM8K、代码）上报 IndexError，这几项没有分数。\n"
          "- JetMoE-8B：只有 HF 能跑，HumanEval 每题 133 秒，按\"太慢的不测\"停掉；只有 avg8、GSM8K。\n"
          "- ERNIE 的 MBPP 0.2 明显异常（HumanEval 41.5 正常），没查。\n"
          "- 没测：Instella-MoE、XVERSE-MoE（HF 路径太慢）；Fairseq MoE 15B（不在 HF 上）。MiniCPM5-Midtrain 只有 BPB，组评测排队中。\n")
open(out, "w").write("".join(md)); print("written", out, len(keys), "models")
