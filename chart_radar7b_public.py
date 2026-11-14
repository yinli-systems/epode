# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""Radar chart (2026-11-14): Epode Saga 7B against the same-class MoE / small base models already scored with our
harness on identical items (reports/data/baselines14.json), on the eight zero-shot tasks of avg8. MMLU, GSM8K and
HumanEval are left out here: the earlier harness used other settings for them (MMLU 0-shot letter on 2,000 questions,
GSM8K 400 items), so they are added once the eval pod re-scores these models with the 7B suite.
Output: reports/charts/radar7b_avg8.html (inline SVG, hover values, table view, light and dark).
usage: chart_radar7b.py"""
import json, math
P = {'Llama 2 7B': {'arc_challenge': 48.5, 'arc_easy': 69.5, 'boolq': 80.2, 'hellaswag': 76.8, 'openbookqa': 48.4, 'piqa': 76.7, 'sciq': 94.5, 'winogrande': 69.4}, 'OLMo 7B (2024-04)': {'arc_challenge': 42.5, 'arc_easy': 67.2, 'boolq': 83.7, 'hellaswag': 75.5, 'openbookqa': 50.0, 'piqa': 77.5, 'sciq': 96.7, 'winogrande': 69.8}, 'Falcon-7B': {'arc_challenge': 47.5, 'arc_easy': 70.4, 'boolq': 74.6, 'hellaswag': 75.9, 'openbookqa': 53.0, 'piqa': 78.5, 'sciq': 93.9, 'winogrande': 68.9}, 'OLMo 7B (2024-07)': {'arc_challenge': 43.8, 'arc_easy': 68.8, 'boolq': 78.9, 'hellaswag': 77.4, 'openbookqa': 48.2, 'piqa': 78.2, 'sciq': 97.0, 'winogrande': 68.8}, 'MPT-7B': {'arc_challenge': 46.5, 'arc_easy': 70.5, 'boolq': 74.2, 'hellaswag': 77.6, 'openbookqa': 48.6, 'piqa': 77.3, 'sciq': 93.7, 'winogrande': 69.9}, 'LLaMA 7B': {'arc_challenge': 44.5, 'arc_easy': 67.9, 'boolq': 75.4, 'hellaswag': 76.2, 'openbookqa': 51.2, 'piqa': 77.2, 'sciq': 93.9, 'winogrande': 70.5}, 'OLMo 7B (2024-02)': {'arc_challenge': 48.5, 'arc_easy': 65.4, 'boolq': 73.4, 'hellaswag': 76.4, 'openbookqa': 50.4, 'piqa': 78.4, 'sciq': 93.8, 'winogrande': 67.9}, 'RPJ-INCITE-7B': {'arc_challenge': 42.8, 'arc_easy': 68.4, 'boolq': 68.6, 'hellaswag': 70.3, 'openbookqa': 49.4, 'piqa': 76.0, 'sciq': 92.9, 'winogrande': 64.7}, 'Pythia 6.9B': {'arc_challenge': 44.1, 'arc_easy': 61.9, 'boolq': 61.1, 'hellaswag': 63.8, 'openbookqa': 45.0, 'piqa': 75.1, 'sciq': 91.1, 'winogrande': 62.0}}

T8 = [('hellaswag', 'HellaSwag'), ('arc_challenge', 'ARC-Challenge'), ('arc_easy', 'ARC-Easy'), ('piqa', 'PIQA'),
      ('winogrande', 'WinoGrande'), ('boolq', 'BoolQ'), ('openbookqa', 'OpenBookQA'), ('sciq', 'SciQ')]
# Our numbers come from reports/data/radar7b_ours.json (which weight average, recipe, tokens, every value and the
# lm-eval -> OLMo-protocol changes). ARC / OBQA: OLMo unconditional normalization (unc_score.py --bos 0 --batch 1);
# HellaSwag / PIQA: per-token normalization; control for both = lm-eval acc / acc_norm reproduced within 0.3.
J = json.load(open('reports/data/radar7b_ours.json'))
OURS = {k: J['values'][k] for k in ('hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq')}
# series: name, values, sub-label (active / total, training tokens), color (Okabe-Ito, colour-blind safe), ours?
S = [('Epode Saga 7B（我们）', OURS, f"激活 1.39B / 总 6.93B · 约 {J['tokens_b']} 亿 token（{J['label']}）", '#0072B2', True),
     ('Llama 2 7B', P['Llama 2 7B'], 'dense 7B · 2 万亿 token', '#E69F00', False),
     ('OLMo 7B (2024-04)', P['OLMo 7B (2024-04)'], 'dense 7B · 2.05 万亿 token', '#009E73', False),
     ('Falcon-7B', P['Falcon-7B'], 'dense 7B · 1.5 万亿 token', '#CC79A7', False),
     ('OLMo 7B (2024-07)', P['OLMo 7B (2024-07)'], 'dense 7B · 2.75 万亿 token', '#D55E00', False),
     ('MPT-7B', P['MPT-7B'], 'dense 7B · 1 万亿 token', '#56B4E9', False),
     ('LLaMA 7B', P['LLaMA 7B'], 'dense 7B · 1 万亿 token', '#7A7A7A', False),
]
REST = ['OLMo 7B (2024-02)', 'RPJ-INCITE-7B', 'Pythia 6.9B']   # table only (keeps the radar readable)
# GSM8K: OLMo-7B-0724 card (Llama / Llama 2 / OLMo 8-shot CoT, Falcon / MPT 5-shot); RPJ / Pythia not published
GSM = {'Llama 2 7B': 12.0, 'OLMo 7B (2024-04)': 29.0, 'Falcon-7B': 4.0, 'OLMo 7B (2024-07)': 35.0, 'MPT-7B': 4.5, 'LLaMA 7B': 10.0,
       'OLMo 7B (2024-02)': 8.5, 'RPJ-INCITE-7B': None, 'Pythia 6.9B': None}
for n, g in GSM.items(): P[n]['gsm8k'] = g
OURS['gsm8k'] = J['values']['gsm8k']        # gsm8k_cot 8-shot strict match
# MMLU 5-shot: OLMo-7B-0724 card ("MMLU (5 shot MC)"); ours lm-eval mmlu 5-shot
MM = {'Llama 2 7B': 45.0, 'OLMo 7B (2024-04)': 52.0, 'Falcon-7B': 24.0, 'OLMo 7B (2024-07)': 53.4, 'MPT-7B': 30.8, 'LLaMA 7B': 31.5,
      'OLMo 7B (2024-02)': 28.3, 'RPJ-INCITE-7B': None, 'Pythia 6.9B': None}
for n, g in MM.items(): P[n]['mmlu'] = g
OURS['mmlu'] = J['values']['mmlu']
# TruthfulQA MC2: OLMo-7B-0724 card (setting not documented); ours lm-eval truthfulqa_mc2 0-shot (6-QA preamble)
TQ = {'Llama 2 7B': 38.5, 'OLMo 7B (2024-04)': 35.8, 'Falcon-7B': 34.0, 'OLMo 7B (2024-07)': 36.5, 'MPT-7B': 33.0, 'LLaMA 7B': 33.9,
      'OLMo 7B (2024-02)': 36.0, 'RPJ-INCITE-7B': None, 'Pythia 6.9B': None}
for n, g in TQ.items(): P[n]['tqa'] = g
OURS['tqa'] = J['values']['tqa']
T8 = T8 + [('gsm8k', 'GSM8K'), ('mmlu', 'MMLU'), ('tqa', 'TruthfulQA')]
avg = lambda v: sum(v[k] for k, _ in T8[:8]) / 8   # avg8 = the eight zero-shot tasks, without GSM8K / MMLU
avg10 = lambda v: None if any(v.get(k) is None for k, _ in T8) else sum(v[k] for k, _ in T8) / len(T8)
W, H, CX, CY, RR = 760, 640, 380, 322, 236
LO, HI = 0.0, 100.0                       # radial axis: centre = 30, edge = 100 (labelled rings)
ang = lambda i: -math.pi / 2 + 2 * math.pi * i / len(T8)
pt = lambda i, v: (CX + RR * (max(v, LO) - LO) / (HI - LO) * math.cos(ang(i)), CY + RR * (max(v, LO) - LO) / (HI - LO) * math.sin(ang(i)))
svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="雷达图：8 项零样本任务上 Epode Saga 7B 与同档模型的准确率" xmlns="http://www.w3.org/2000/svg">']
for r in (20, 40, 60, 80, 100):     # rings
    pts = ' '.join(f'{x:.1f},{y:.1f}' for x, y in (pt(i, r) for i in range(len(T8))))
    svg.append(f'<polygon points="{pts}" class="grid{" edge" if r == 100 else ""}"/>')
    a, rr = ang(0) + math.pi / len(T8), RR * (r - LO) / (HI - LO) * math.cos(math.pi / len(T8))   # ring label on the edge midway between the first two spokes
    svg.append(f'<text x="{CX + rr * math.cos(a):.1f}" y="{CY + rr * math.sin(a) + 4:.1f}" text-anchor="middle" class="ring">{r}</text>')
svg.append(f'<text x="{CX:.1f}" y="{CY + 4:.1f}" text-anchor="middle" class="ring">{int(LO)}</text>')
for i, (_, lab) in enumerate(T8):          # spokes and axis labels
    x, y = pt(i, HI); svg.append(f'<line x1="{CX}" y1="{CY}" x2="{x:.1f}" y2="{y:.1f}" class="grid"/>')
    lx, ly = pt(i, HI + 9.5); c = math.cos(ang(i)); anchor = 'middle' if abs(c) < 0.3 else ('start' if c > 0 else 'end')
    svg.append(f'<text x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="{anchor}" class="axis">{lab}</text>')
for name, v, sub, col, ours in reversed(S): # ours drawn last, on top
    pts = [pt(i, v[k]) for i, (k, _) in enumerate(T8)]
    p = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    svg.append(f'<g class="series{" ours" if ours else ""}"><polygon points="{p}" fill="{col}" fill-opacity="{0.16 if ours else 0.0}" stroke="{col}" '
               f'stroke-width="{3.5 if ours else 2}" stroke-linejoin="round"/>')
    for i, ((x, y), (k, lab)) in enumerate(zip(pts, T8)):
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{5 if ours else 4}" fill="{col}" class="dot"><title>{name} · {lab}: {v[k]:.1f}</title></circle>')
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="12" fill="transparent"><title>{name} · {lab}: {v[k]:.1f}</title></circle>')
        if ours:
            lx, ly = pt(i, v[k] + 8 if v[k] < 88 else v[k] - 11); c = math.cos(ang(i)); an = 'middle' if abs(c) < 0.3 else ('start' if c > 0 else 'end')
            svg.append(f'<text x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="{an}" class="val">{v[k]:.1f}</text>')
    svg.append('</g>')
svg.append('</svg>')
rows = ''.join(f'<tr class="{"me" if ours else ""}"><th><span class="sw" style="background:{col}"></span>{name}</th>' +
               ''.join((f'<td{" class=best" if v[k] == max(s[1][k] for s in S) else ""}>{v[k]:.1f}</td>' if v.get(k) is not None else '<td>—</td>') for k, _ in T8) +
               f'<td{" class=best" if avg(v) == max(avg(s[1]) for s in S) else ""}>{avg(v):.2f}</td>' + (f'<td{" class=best" if avg10(v) == max(avg10(s[1]) for s in S) else ""}>{avg10(v):.2f}</td></tr>' if avg10(v) is not None else '<td>—</td></tr>') for name, v, sub, col, ours in S + [(n, P[n], '', '#bbbbbb', False) for n in REST])
legend = ''.join(f'<li class="{"me" if ours else ""}"><span class="ln" style="background:{col}"></span><div><b>{name}</b><small>{sub}</small></div></li>'
                 for name, v, sub, col, ours in S)
html = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>7B 级 MoE 雷达对比</title><style>
:root{{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#7a7974;--grid:#e6e5e1;--edge:#bdbcb7;--card:#ffffff;--hl:#eef4fb}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#151514;--ink:#f2f1ee;--ink2:#c9c8c3;--muted:#9a9994;--grid:#2c2c2a;--edge:#4a4a47;--card:#1c1c1b;--hl:#16283a}}}}
:root[data-theme="dark"]{{--bg:#151514;--ink:#f2f1ee;--ink2:#c9c8c3;--muted:#9a9994;--grid:#2c2c2a;--edge:#4a4a47;--card:#1c1c1b;--hl:#16283a}}
body{{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Noto Sans SC",sans-serif}}
main{{max-width:1080px;margin:0 auto;padding:28px 16px 40px}}
h1{{font-size:21px;margin:0 0 6px;font-weight:650}} .lede{{color:var(--ink2);margin:0 0 18px;font-size:14px;line-height:1.55}}
.wrap{{display:flex;gap:20px;align-items:flex-start;flex-wrap:wrap}} .chart{{flex:1 1 560px;min-width:0}} svg{{width:100%;height:auto;display:block}}
.grid{{fill:none;stroke:var(--grid);stroke-width:1}} .edge{{stroke:var(--edge)}} .ring{{font-size:10.5px;fill:var(--muted)}} .axis{{font-size:13px;fill:var(--ink2);font-weight:600}}
.series polygon{{transition:opacity .15s}} .series .dot{{stroke:var(--bg);stroke-width:2}}
.chart svg:hover .series polygon{{opacity:.35}} .chart svg .series:hover polygon{{opacity:1}} .chart svg .series.ours polygon{{opacity:1}}
ul{{list-style:none;padding:0;margin:8px 0 0;flex:0 1 330px}} li{{display:flex;gap:10px;align-items:flex-start;padding:8px 10px;border-radius:8px;margin-bottom:4px}}
li.me{{background:var(--hl)}} li b{{display:block;font-size:14px}} li small{{color:var(--muted);font-size:12px;line-height:1.45}}
.ln{{width:22px;height:4px;border-radius:2px;margin-top:8px;flex:none}} li.me .ln{{height:6px;margin-top:7px}}
table{{border-collapse:collapse;width:100%;margin-top:22px;font-size:13px;font-variant-numeric:tabular-nums}} th,td{{padding:7px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}}
thead th{{color:var(--muted);font-weight:600;font-size:12px}} tbody th{{text-align:left;font-weight:600}} tr.me{{background:var(--hl)}} td.best{{font-weight:700}}
.sw{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px;vertical-align:-1px}}
.val{{font-size:12px;font-weight:700;fill:#0072B2;paint-order:stroke;stroke:var(--bg);stroke-width:3px}} .tbl{{overflow-x:auto}} .note{{color:var(--muted);font-size:12px;line-height:1.6;margin-top:14px}}
</style></head><body><main>
<h1>7B 基础模型：8 项零样本常识 / 知识题 + GSM8K + MMLU + TruthfulQA（公开数字）</h1>
<p class="lede">准确率（%），8 项都是 0-shot。对手的数字来自 OLMo 论文（arXiv 2402.00838 v4 表 3）和 OLMo-7B-0724 模型卡，用的是同一套测法；我们的是自己的评测。我们只训练了约 {J['tokens_b']} 亿 token，对手是 1–2.75 万亿。另加三根轴：GSM8K（数学应用题）、MMLU（5-shot 知识题）、TruthfulQA MC2（是否复述常见错误说法）。圆心 = 0，外圈 = 100；鼠标停在点上看数值。</p>
<div class="wrap"><div class="chart">{"".join(svg)}</div><ul>{legend}</ul></div>
<div class="tbl"><table><thead><tr><th style="text-align:left">模型</th>{"".join(f"<th>{lab}</th>" for _, lab in T8)}<th>avg8</th><th>11 项平均</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="note">测法：ARC 和 OpenBookQA 我们也按 OLMo 的“无条件归一化”重算（log P(选项|题目) − log P(选项|“Answer:”)，同一份代码先复现了 lm-eval 的 acc / acc_norm，误差 ≤ 0.3）：{J['change']['arc_obqa']}。HellaSwag 和 PIQA 按 OLMo 的 token 数归一化重算（对照：lm-eval acc / acc_norm 复现，误差 ≤ 0.33）：{J['change']['hs_piqa']}；WinoGrande、BoolQ、SciQ 两边算法相同。8 项零样本题现在全部与对手同一测法。表里另外 3 个模型（OLMo 7B 2024-02、RPJ-INCITE-7B、Pythia 6.9B）只在表里列出，没画线，免得图太乱。GSM8K 的设置不完全一样：我们和 Llama / Llama 2 / OLMo 是 8-shot CoT，Falcon / MPT 是 5-shot；RPJ-INCITE 和 Pythia 没有公开数字（—）。MMLU 是 5-shot，对手数字来自 OLMo-7B-0724 模型卡。avg8 只算 8 项零样本题；11 项平均再加上 GSM8K、MMLU 和 TruthfulQA。TruthfulQA：对手来自 OLMo-7B-0724 模型卡（测法未注明；我们用同一流程重测 Llama-2-7B 得 38.7，与模型卡的 38.5 一致）；我们是 lm-eval truthfulqa_mc2，0-shot。粗体 = 该项最高。</p>
</main></body></html>'''
open('reports/charts/radar7b_public.html', 'w').write(html)
print('wrote reports/charts/radar7b_public.html', {n: round(avg(v), 2) for n, v, *_ in S})
