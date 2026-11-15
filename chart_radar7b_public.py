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
S = [('Epode Saga 7B (ours)', OURS, f"MoE, 1.39B active / 6.93B total · about {J['tokens_b']}B tokens ({J['label']})", '#0072B2', True),
     ('Llama 2 7B', P['Llama 2 7B'], 'dense 7B · 2T tokens', '#E69F00', False),
     ('OLMo 7B (2024-04)', P['OLMo 7B (2024-04)'], 'dense 7B · 2.05T tokens', '#009E73', False),
     ('Falcon-7B', P['Falcon-7B'], 'dense 7B · 1.5T tokens', '#CC79A7', False),
     ('OLMo 7B (2024-07)', P['OLMo 7B (2024-07)'], 'dense 7B · 2.75T tokens', '#D55E00', False),
     ('MPT-7B', P['MPT-7B'], 'dense 7B · 1T tokens', '#56B4E9', False),
     ('LLaMA 7B', P['LLaMA 7B'], 'dense 7B · 1T tokens', '#7A7A7A', False),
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
# COPA (0-shot): OLMo-7B-0424 / 0724 model cards (Llama-7b 91, Llama2-7b 86, Falcon-7b 86, Mpt-7b 85, OLMo-7B 90,
# OLMo 7B April 2024 86, OLMo 7B July 2024 84); the OLMo paper has no COPA; RPJ-INCITE / Pythia not published. Ours: lm-eval copa.
CP = {'Llama 2 7B': 86.0, 'OLMo 7B (2024-04)': 86.0, 'Falcon-7B': 86.0, 'OLMo 7B (2024-07)': 84.0, 'MPT-7B': 85.0, 'LLaMA 7B': 91.0,
      'OLMo 7B (2024-02)': 90.0, 'RPJ-INCITE-7B': None, 'Pythia 6.9B': None}
for n, g in CP.items(): P[n]['copa'] = g
OURS['copa'] = J['values']['copa']
# HumanEval (0-shot) / MBPP (3-shot), pass@1: no comparable published numbers for most of these models, so every value
# on these two axes is our own run with one harness (lm-eval 0.4.13 through vLLM, runs17/v8/code_base*.sh; control:
# Llama-2-7B 13.4 / 23.0 against its paper's 12.8 / 20.8). Data: reports/data/radar7b_code.json
C = json.load(open('reports/data/radar7b_code.json'))
for n in P: P[n]['humaneval'], P[n]['mbpp'] = C.get(n, {}).get('humaneval'), C.get(n, {}).get('mbpp')
OURS['humaneval'], OURS['mbpp'] = J['values']['humaneval'], J['values']['mbpp']
T8 = T8 + [('copa', 'COPA'), ('gsm8k', 'GSM8K'), ('mmlu', 'MMLU'), ('tqa', 'TruthfulQA'), ('humaneval', 'HumanEval'), ('mbpp', 'MBPP')]
T8 = [(k, l) for k, l in T8 if all(s[1].get(k) is not None for s in S)]   # an axis appears once every plotted model has a number
HAS = {k for k, _ in T8}
A8_KEYS = {"hellaswag", "arc_challenge", "arc_easy", "piqa", "winogrande", "boolq", "openbookqa", "sciq"}
avg = lambda v: sum(v[k] for k, _ in T8[:8]) / 8   # avg8 = the eight zero-shot tasks, without GSM8K / MMLU
avg10 = lambda v: None if any(v.get(k) is None for k, _ in T8) else sum(v[k] for k, _ in T8) / len(T8)
W, H, CX, CY, RR = 780, 650, 390, 326, 236
LO, HI = 0.0, 100.0                       # radial axis: centre = 30, edge = 100 (labelled rings)
ang = lambda i: -math.pi / 2 + 2 * math.pi * i / len(T8)
pt = lambda i, v: (CX + RR * (max(v, LO) - LO) / (HI - LO) * math.cos(ang(i)), CY + RR * (max(v, LO) - LO) / (HI - LO) * math.sin(ang(i)))
svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Radar chart: accuracy of Epode Saga 7B and public 7B base models on 12 tasks" xmlns="http://www.w3.org/2000/svg">']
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
html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>7B Base Model Radar</title><style>
:root{{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#7a7974;--grid:#e6e5e1;--edge:#bdbcb7;--card:#ffffff;--hl:#eef4fb}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#151514;--ink:#f2f1ee;--ink2:#c9c8c3;--muted:#9a9994;--grid:#2c2c2a;--edge:#4a4a47;--card:#1c1c1b;--hl:#16283a}}}}
:root[data-theme="dark"]{{--bg:#151514;--ink:#f2f1ee;--ink2:#c9c8c3;--muted:#9a9994;--grid:#2c2c2a;--edge:#4a4a47;--card:#1c1c1b;--hl:#16283a}}
body{{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Noto Sans SC",sans-serif}}
main{{max-width:1200px;margin:0 auto;padding:28px 16px 40px}}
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
<h1>7B base models: eight zero-shot tasks plus {", ".join(l for k, l in T8 if k not in A8_KEYS)}</h1>
<p class="lede">Accuracy (%{", pass@1 for code" if "humaneval" in HAS else ""}). The eight zero-shot tasks use the OLMo evaluation protocol; the public models' numbers are the published ones from the OLMo paper (arXiv 2402.00838 v4, table 3) and the OLMo-7B-0424 / 0724 model cards. Ours are our own runs. Saga has seen about {J['tokens_b']}B training tokens; the other models 1T to 2.75T. Extra axes: {', '.join(x for k, x in (('copa', 'COPA (causal reasoning, 0-shot)'), ('gsm8k', 'GSM8K (grade-school maths)'), ('mmlu', 'MMLU (5-shot knowledge)'), ('tqa', 'TruthfulQA MC2 (avoiding common misconceptions)'), ('humaneval', 'HumanEval (code, 0-shot, pass@1)'), ('mbpp', 'MBPP (code, 3-shot, pass@1)')) if k in HAS)}. Centre = 0, outer ring = 100; hover a point for its value.</p>
<div class="wrap"><div class="chart">{"".join(svg)}</div><ul>{legend}</ul></div>
<div class="tbl"><table><thead><tr><th style="text-align:left">Model</th>{"".join(f"<th>{lab}</th>" for _, lab in T8)}<th>avg8</th><th>{len(T8)}-task avg</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="note">Protocol. ARC and OpenBookQA use OLMo's unconditional normalisation (log P(answer | question) &minus; log P(answer | "Answer:")); the same code first reproduced lm-eval's acc / acc_norm within 0.3: {J['change']['arc_obqa']}. HellaSwag and PIQA use per-token normalisation (control within 0.33): {J['change']['hs_piqa']}. WinoGrande, BoolQ and SciQ are scored the same way on both sides, so all eight zero-shot tasks match the public protocol. Three more models (OLMo 7B 2024-02, RPJ-INCITE-7B, Pythia 6.9B) are listed in the table only, to keep the chart readable. GSM8K settings differ slightly: ours and Llama / Llama 2 / OLMo are 8-shot chain of thought, Falcon / MPT 5-shot; RPJ-INCITE and Pythia have no published number (&mdash;). MMLU is 5-shot, public numbers from the OLMo-7B-0724 card. TruthfulQA: public numbers from the OLMo-7B-0724 card (setting not stated; our pipeline gives 38.7 for Llama-2-7B against the card's 38.5); ours is lm-eval truthfulqa_mc2, 0-shot. {'COPA: public numbers from the OLMo-7B-0424 / 0724 cards (the OLMo paper has no COPA); ours is lm-eval copa, 0-shot, 100 questions. ' if 'copa' in HAS else ''}avg8 = the eight zero-shot tasks of the OLMo paper; the {len(T8)}-task average adds the other axes.{' HumanEval and MBPP: every model, ours included, was run by us with the same harness (lm-eval 0.4.13 through vLLM, greedy pass@1); the same pipeline gives Llama-2-7B 13.4 / 23.0 against the 12.8 / 20.8 of its paper.' if 'humaneval' in HAS else ''} Bold = best in the column.</p>
</main></body></html>'''
open('reports/charts/radar7b_public.html', 'w').write(html)
print('wrote reports/charts/radar7b_public.html', {n: round(avg(v), 2) for n, v, *_ in S})
