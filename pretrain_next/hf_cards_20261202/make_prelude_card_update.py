#!/usr/bin/env python3
"""make_prelude_card_update.py: insert an "Update (December 2026)" section about
the Epode 1B dense successor run into the epode-ai/Prelude-1B-Base card, right before "## Quick start". Numbers come from results.json
(filled from the pod's full_eval / avg8 / BPB outputs). usage: make_prelude_card_update.py results.json README_orig.md README_new.md"""
import json, sys
R = json.load(open(sys.argv[1])); src = open(sys.argv[2]).read()
f = lambda v, d=2: "–" if v is None else f"{v:.{d}f}"


def row(name, key, d=2, better="high"):
    a, b, q = R["prelude"].get(key), R["dense1b"].get(key), R["qwen05"].get(key)
    mark = ""
    if a is not None and b is not None:
        mark = " ▲" if (b > a if better == "high" else b < a) else (" ▼" if (b < a if better == "high" else b > a) else "")
    return f"| {name} | {f(a, d)} | **{f(b, d)}**{mark} | {f(q, d)} |"


sec = f"""## Update (December 2026): Epode 1B dense, the successor run

Prelude-1B was our first from-scratch 1B experiment (one NVIDIA L20, English only). Its successor at the same scale was trained in
December 2026 with the Epode pretraining pipeline: a **1.12B-parameter dense model** (d_model 2048, 20 layers, GQA 16/4, gated attention,
65,536-token tokenizer shared with the Epode MoE family) trained on **{f(R['dense1b']['tokens_B'], 1)}B tokens** on 2× NVIDIA B300 with a
warmup–stable–decay schedule. Its mixture is multilingual: roughly one third English web (education-weighted FineWeb-Edu, DCLM,
Nemotron-CC), plus Chinese, code, mathematics and reference text, all deduplicated and 13-gram decontaminated against the evaluation
suites. **Its weights are not published yet**; this section reports how it compares with Prelude-1B.

All rows below were measured by us with the same harness (lm-eval 0.4.13, BF16) on all three models, so they are directly comparable;
Prelude's scores here can differ slightly from the 0.4.9 numbers further down (7-task macro 51.09 here vs 51.26 on this card).

| Benchmark (shots, metric) | Prelude-1B | Epode 1B dense | Qwen2.5-0.5B (reference) |
|---|---:|---:|---:|
| **English** | | | |
{row("8-task common-sense average (0-shot)¹", "avg8")}
{row("7-task macro, this card's protocol (0-shot)", "seven")}
{row("MMLU (5-shot, acc)", "mmlu")}
| **Chinese** | | | |
{row("CMMLU (0-shot, acc)", "cmmlu")}
{row("C-Eval valid (0-shot, acc)", "ceval")}
| **Mathematics** | | | |
{row("GSM8K (5-shot, flexible exact match)", "gsm8k")}
| **Code** | | | |
{row("HumanEval (0-shot, pass@1, greedy)", "humaneval")}
{row("MBPP (3-shot, pass@1, greedy)", "mbpp")}
{row("MBPP, few-shot line endings normalised² (3-shot, pass@1)", "mbpp_lf")}
| **Language modelling (held-out Epode eval set, bits per byte, lower is better)** | | | |
{row("All domains", "bpb_all", 3, "low")}
{row("English", "bpb_en", 3, "low")}
{row("Chinese", "bpb_zh", 3, "low")}
{row("Mathematics", "bpb_math", 3, "low")}
| **Training** | | | |
| Tokens | 20.0B (English) | **{f(R['dense1b']['tokens_B'], 1)}B** (≈⅓ English) | 18T (reported) |
| Training compute, 6ND | 1.32 × 10²⁰ FLOPs | **{f(R['dense1b']['compute_e20'], 2)} × 10²⁰ FLOPs** | – |

¹ HellaSwag, ARC-Easy, ARC-Challenge, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ; acc_norm (WinoGrande, BoolQ: acc).
² MBPP's three few-shot examples use Windows line endings (`\\r\\n`). Our pipeline normalises `\\r` away, so the successor never saw that character and its MBPP output degrades; `mbpp_lf` is the same task with only those line endings normalised (problems, tests and scoring unchanged). Qwen2.5-0.5B scores about the same on both.
▲ / ▼ = better / worse than Prelude-1B.

What this shows, plainly:

- On English common-sense benchmarks the successor **matches Prelude-1B with fewer English tokens** (the 7-task macro is a tie; it wins
  HellaSwag, WinoGrande, BoolQ, OpenBookQA and SciQ, and still trails on ARC-Easy, ARC-Challenge and PIQA).
- Its advantage is breadth: it models Chinese, code and mathematics far better (bits per byte), which Prelude-1B was never trained for, and it is
  clearly ahead on code and maths benchmarks (HumanEval 9.8 vs 0.6, GSM8K 4.3 vs 1.5), though still far behind Qwen2.5-0.5B there.
- Knowledge-heavy multiple choice (MMLU, CMMLU, C-Eval) stays near chance for both 1B models at this token budget; Qwen2.5-0.5B, trained
  on about 1000× more tokens, is far ahead there.
- Greedy repetition on 20 open-ended English prompts: the successor loops on {f(R['dense1b'].get('loop_en'), 0)}% of them, Prelude-1B on
  {f(R['prelude'].get('loop_en'), 0)}%.

![Epode 1B dense against Prelude's compute-efficiency comparison](https://huggingface.co/epode-ai/Prelude-1B-Base/resolve/main/assets/epode-1b-dense-efficiency.png)

"""
anchor = "## Quick start"
assert anchor in src and "## Update (December 2026)" not in src
out = src.replace(anchor, sec + anchor, 1)
open(sys.argv[3], "w").write(out)
print("ok", len(src), "->", len(out))
