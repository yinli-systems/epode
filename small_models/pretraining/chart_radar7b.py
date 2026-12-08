#!/usr/bin/env python3
"""Radar chart (2026-11-14): Epode Saga 7B against the same-class MoE / small base models already scored with our
harness on identical items (results/data/baselines14.json), on the eight zero-shot tasks of avg8. MMLU, GSM8K and
HumanEval are left out here: the earlier harness used other settings for them (MMLU 0-shot letter on 2,000 questions,
GSM8K 400 items), so they are added once the eval pod re-scores these models with the 7B suite.
Output: results/charts/radar7b_avg8.html (inline SVG, hover values, table view, light and dark).
usage: chart_radar7b.py"""
import json, math
B = json.load(open('results/data/baselines14.json'))
T8 = [('hellaswag', 'HellaSwag'), ('arc_challenge', 'ARC-Challenge'), ('arc_easy', 'ARC-Easy'), ('piqa', 'PIQA'),
      ('winogrande', 'WinoGrande'), ('boolq', 'BoolQ'), ('openbookqa', 'OpenBookQA'), ('sciq', 'SciQ')]
OURS = dict(hellaswag=63.83, arc_challenge=49.91, arc_easy=79.08, piqa=76.17, winogrande=66.85, boolq=72.02, openbookqa=41.6, sciq=97.1)   # v_eq3, eval pod 2026-11-14 17:44
# series: name, values, sub-label (active / total, training tokens), color (Okabe-Ito, colour-blind safe), ours?
S = [('Epode Saga 7B（我们）', OURS, '激活 1.39B / 总 6.93B · 训练约 590 亿 token（权重平均：soup6 + 27,000 + 28,000 步各 1/3）', '#0072B2', True),
     ('OLMoE-1B-7B-0125', B['allenai__OLMoE-1B-7B-0125'], '激活 1.3B / 总 6.9B · 5.0 万亿 token', '#E69F00', False),
     ('IBM moe-7b-1b-active', B['ibm-research__moe-7b-1b-active-shared-experts'], '激活 1B / 总 6.4B · 训练量未公开', '#009E73', False),
     ('Granite-3.1-3B-A800M', B['ibm-granite__granite-3.1-3b-a800m-base'], '激活 0.8B / 总 3.3B · 10 万亿 token', '#CC79A7', False),
     ('Qwen3-1.7B-Base', B['Qwen__Qwen3-1.7B-Base'], 'dense 1.7B · 36 万亿 token', '#D55E00', False)]
avg = lambda v: v['avg8'] if 'avg8' in v else sum(v[k] for k, _ in T8) / 8
W, H, CX, CY, RR = 760, 640, 380, 322, 236
LO, HI = 30.0, 100.0                       # radial axis: centre = 30, edge = 100 (labelled rings)
ang = lambda i: -math.pi / 2 + 2 * math.pi * i / len(T8)
pt = lambda i, v: (CX + RR * (max(v, LO) - LO) / (HI - LO) * math.cos(ang(i)), CY + RR * (max(v, LO) - LO) / (HI - LO) * math.sin(ang(i)))
svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="雷达图：8 项零样本任务上 Epode Saga 7B 与同档模型的准确率" xmlns="http://www.w3.org/2000/svg">']
for r in (40, 50, 60, 70, 80, 90, 100):     # rings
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
            lx, ly = pt(i, v[k] + 8); c = math.cos(ang(i)); an = 'middle' if abs(c) < 0.3 else ('start' if c > 0 else 'end')
            svg.append(f'<text x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="{an}" class="val">{v[k]:.1f}</text>')
    svg.append('</g>')
svg.append('</svg>')
rows = ''.join(f'<tr class="{"me" if ours else ""}"><th><span class="sw" style="background:{col}"></span>{name}</th>' +
               ''.join(f'<td{" class=best" if v[k] == max(s[1][k] for s in S) else ""}>{v[k]:.1f}</td>' for k, _ in T8) +
               f'<td{" class=best" if avg(v) == max(avg(s[1]) for s in S) else ""}>{avg(v):.2f}</td></tr>' for name, v, sub, col, ours in S)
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
<h1>同档 MoE 基础模型：8 项零样本常识 / 知识题</h1>
<p class="lede">准确率（%），同一批题目、同一种计分：acc_norm，WinoGrande 和 BoolQ 用 acc。我们只训练了约 590 亿 token，对手是 5–36 万亿。圆心 = 30，外圈 = 100；鼠标停在点上看数值，停在某条线上可以单独高亮它。</p>
<div class="wrap"><div class="chart">{"".join(svg)}</div><ul>{legend}</ul></div>
<div class="tbl"><table><thead><tr><th style="text-align:left">模型</th>{"".join(f"<th>{lab}</th>" for _, lab in T8)}<th>avg8</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="note">我们的分数：fulleval7b.py（lm-eval 0.4.13），每道题都算，2026-11-14。对手：results/data/baselines14.json（同一批题目，eval_hf14.py）。粗体 = 该项最高。
MMLU、GSM8K、HumanEval 这次不画：旧评测里这几项的设置不同（MMLU 0-shot 字母、2,000 题；GSM8K 400 题），等评测机用和我们完全相同的流程重跑这些模型后再加进来。</p>
</main></body></html>'''
open('results/charts/radar7b_avg8.html', 'w').write(html)
print('wrote results/charts/radar7b_avg8.html', {n: round(avg(v), 2) for n, v, *_ in S})
