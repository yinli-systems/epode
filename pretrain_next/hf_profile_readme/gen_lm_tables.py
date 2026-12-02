#!/usr/bin/env python3
"""Build the README 'Language modelling on held-out text' tables straight from the result files (no hand-copied numbers).
Run on the new pod: python3 gen_lm_tables.py > lm_tables.md"""
import json, os
V = "/opt/pretrain_next/evalsci/valsuite"
ROWS = [  # (key, display, total/active, kind)
    ("note_base", "[Note 0.5B](https://huggingface.co/Epode/Note-0.5B-Base) base", "0.49B / 0.17B", "epode"),
    ("verse_base", "[Verse 1B](https://huggingface.co/Epode/Verse-1B-Base) base", "1.12B / 0.31B", "epode"),
    ("canto_base", "[Canto 3.3B](https://huggingface.co/Epode/Canto-3.3B-Base) base", "3.30B / 0.87B", "epode"),
    ("saga7b_base", "**[Saga 7B](https://huggingface.co/Epode/Saga-7B-Base) base**", "6.93B / 1.39B", "epode"),
    ("prelude1b", "[Prelude-1B-Base](https://huggingface.co/Epode/Prelude-1B-Base) (dense)", "1.10B", "epode"),
    ("lyric135m", "[Lyric-135M](https://huggingface.co/Epode/Lyric-135M) (dense)", "0.13B", "epode"),
    ("qwen25_0.5B", "Qwen2.5-0.5B base", "0.49B", "ref"), ("qwen25_1.5B", "Qwen2.5-1.5B base", "1.54B", "ref"),
    ("qwen25_3B", "Qwen2.5-3B base", "3.09B", "ref"), ("qwen25_7B", "Qwen2.5-7B base", "7.62B", "ref"),
]
def f(x): return "–" if x is None else f"{x:.3f}"
print("| Model | Params (total / active) | **main BPB** | Code | English | Maths | Chinese | Paloma (16 sources) |")
print("|---|---|--:|--:|--:|--:|--:|--:|")
for k, name, par, kind in ROWS:
    m = f"{V}/main_v2_scores/{k}.main.json"; p = f"{V}/paloma_val_v1_scores/{k}.json"
    if not os.path.exists(m): continue
    d = json.load(open(m)); pal = None
    if os.path.exists(p):
        mm = json.load(open(p))["metrics"]; g = lambda x: mm[x]["value"] if isinstance(mm[x], dict) else mm[x]
        r = [g(x) for x in mm if x.startswith("vs_bpb_") and not x.endswith("_b4k") and x[7:] not in ("en", "zh", "code", "math", "all", "ar", "books", "long")]
        pal = sum(r) / len(r) if r else None
    if kind == "ref" and k == "qwen25_0.5B": print("| *Public reference models* | | | | | | | |")
    print(f"| {name} | {par} | **{f(d['main_bpb'])}** | {f(d['bpb_code'])} | {f(d['bpb_en'])} | {f(d['bpb_math'])} | {f(d['bpb_zh'])} | {f(pal)} |")
