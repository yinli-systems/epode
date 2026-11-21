#!/usr/bin/env python3
"""One grouped bar chart per Epode model (2026-11-21): the model against four public base models of its size class on
eleven benchmarks, every bar from the same harness (lm-eval 0.4.13, the 7B-tier settings, no BOS for the Epode models).

  Public models: reports/baselines_bench26.md (avg8, HellaSwag, PIQA, WinoGrande, BoolQ, ARC-C, MMLU, MMLU-Pro, GSM8K,
                 HumanEval) and reports/data/bench26_code.json (MBPP).
  Note / Verse / Canto: release/data/rel_rows.json (no-BOS runs of the released files) plus, for Verse / Canto, the
                 suite_small.sh rows of the same weights (MMLU, MMLU-Pro, GSM8K, HumanEval, MBPP).
  Saga: the newest scored average Saga v2-preview (x14m), reports/data/bench26_7b.json + its per-task avg8 run.
Form: grouped bars, one percentage axis; colour = model in the validated categorical order (ours always slot 1, blue);
values printed on our bars only; every bar has a <title> (hover) with model, benchmark and score. A HumanEval of 0.00 /
0.61 for a tokenizer family listed as a prompt-format artifact in baselines_bench26.md is drawn as "n/a", not as 0.
Positive controls: each public avg8 read from the markdown must equal bench26_code.json's avg8 for the same model, and
Saga's eight task scores must average to its avg8.
Outputs: reports/charts/bars_{note,verse,canto,saga}.svg
usage: chart_bench_bars.py   (stdlib only)"""
import json, re
from make_report14 import INK, INK2, MUTED, GRID, AXIS, SURF, FONT, esc

PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']   # validate_palette.js: all hard checks pass (light)
COLS = ['avg8', 'hellaswag', 'piqa', 'winogrande', 'boolq', 'arc_challenge', 'mmlu', 'mmlu_pro', 'gsm8k', 'humaneval']
BENCH = [('avg8', 'avg8', 'Summary'), ('hellaswag', 'HellaSwag', 'Commonsense and reading, 0-shot'),
         ('piqa', 'PIQA', None), ('winogrande', 'WinoGrande', None), ('boolq', 'BoolQ', None), ('arc_challenge', 'ARC-Challenge', None),
         ('mmlu', 'MMLU', 'Knowledge, 5-shot'), ('mmlu_pro', 'MMLU-Pro', None),
         ('gsm8k', 'GSM8K', 'Maths and code'), ('humaneval', 'HumanEval', None), ('mbpp', 'MBPP', None)]
SUB = {'gsm8k': '8-shot CoT', 'humaneval': '0-shot', 'mbpp': '3-shot', 'avg8': '8 tasks'}
GSM_ART = {('Qwen/Qwen1.5-MoE-A2.7B', 'gsm8k')}   # baselines_bench26.md: strict match low, no final period
ARTIFACT = ('ibm-granite/', 'tiiuae/', 'huggyllama/', 'NousResearch/Llama-2-13b', 'HuggingFaceTB/SmolLM2', 'ibm-research/')

# ---- public rows
pub, code = {}, json.load(open('reports/data/bench26_code.json'))
for line in open('reports/baselines_bench26.md'):
    m = re.match(r'^\| ([\w.\-]+/[\w.\-]+) \|(.*)\|\s*$', line)
    if m:
        vals = [v.strip() for v in m.group(2).split('|')]
        row = {k: (float(v) if v else None) for k, v in zip(COLS, vals)}
        row['mbpp'] = code.get(m.group(1), {}).get('mbpp')
        assert m.group(1) not in code or abs(code[m.group(1)]['avg8'] - row['avg8']) < 0.006, m.group(1)   # control
        pub[m.group(1)] = row

# ---- ours
rel = json.load(open('release/data/rel_rows.json'))
SUITE = {'verse': dict(mmlu=41.08, mmlu_pro=12.62, gsm8k=20.62, humaneval=14.63, mbpp=15.80),
         'canto': dict(mmlu=47.22, mmlu_pro=19.44, gsm8k=42.68, humaneval=18.90, mbpp=30.80)}
KEYS = dict(mmlu='mmlu_5shot', mmlu_pro='mmlu_pro_5shot', gsm8k='gsm8k_8shot_cot', humaneval='humaneval', mbpp='mbpp')


def ours(m):
    r = dict(rel[m]); out = {k: r.get(k) for k in COLS[:6]}
    for k, rk in KEYS.items():
        out[k] = r.get(rk, SUITE.get(m, {}).get(k))
    return out


ev = json.load(open('reports/evals_1121/ev41/res_x14m/avg8/summary.json'))
sl = json.load(open('reports/data/bench26_7b.json'))['saga_latest']
saga = {'avg8': sl['avg8'], 'mmlu': sl['mmlu'], 'mmlu_pro': sl['mmlu_pro'], 'gsm8k': sl['gsm8k'], 'humaneval': sl['humaneval'], 'mbpp': sl['mbpp']}
X14M = {'hellaswag': 71.63, 'arc_challenge': 48.63, 'piqa': 78.45, 'winogrande': 66.54, 'boolq': 81.1}   # run.log x14m line
saga.update(X14M)
assert abs(sum(saga[k] for k in X14M) + 77.48 + 43.8 + 97.4 - 8 * saga['avg8']) < 0.06, 'Saga avg8 does not match its tasks'

# comparators: same size tier by TOTAL parameters only (no 7B models in the 3.3B chart, and so on).
# (hf id, name, total params B, active params B or None for dense). Totals: reports/data/baselines14.json (counted from the
# weights) where present, otherwise the model card (Llama-3.2-1B 1.24B, Granite-3.3-2B 2.53B, Llama-2-7B 6.74B, OLMo-2-7B 7.30B).
CHARTS = {
    'note': ('Epode Note 0.5B', 0.49, 0.17, '47B tokens', ours('note'),
             [('Qwen/Qwen2.5-0.5B', 'Qwen2.5-0.5B', 0.49, None), ('Qwen/Qwen3-0.6B-Base', 'Qwen3-0.6B-Base', 0.60, None)]),
    'verse': ('Epode Verse 1B', 1.12, 0.31, '54B tokens', ours('verse'),
              [('TinyLlama/TinyLlama_v1.1', 'TinyLlama-1.1B', 1.10, None), ('unsloth/Llama-3.2-1B', 'Llama-3.2-1B', 1.24, None),
               ('ibm-granite/granite-3.1-1b-a400m-base', 'Granite-3.1-1B-A400M', 1.33, 0.40),
               ('allenai/OLMo-2-0425-1B', 'OLMo-2-1B', 1.48, None)]),
    'canto': ('Epode Canto 3.3B', 3.30, 0.87, '112B tokens', ours('canto'),
              [('ibm-granite/granite-3.1-3b-a800m-base', 'Granite-3.1-3B-A800M', 3.30, 0.80),
               ('ibm-granite/granite-3.3-2b-base', 'Granite-3.3-2B', 2.53, None),
               ('Qwen/Qwen3-1.7B-Base', 'Qwen3-1.7B-Base', 1.72, None), ('HuggingFaceTB/SmolLM2-1.7B', 'SmolLM2-1.7B', 1.71, None)]),
    'saga': ('Epode Saga 7B (v2-preview)', 6.93, 1.39, '95B tokens', saga,
             [('ibm-research/moe-7b-1b-active-shared-experts', 'IBM MoE-7B-1B', 6.37, 1.0),
              ('NousResearch/Llama-2-7b-hf', 'Llama-2-7B', 6.74, None),
              ('allenai/OLMoE-1B-7B-0125', 'OLMoE-1B-7B', 6.92, 1.3), ('allenai/OLMo-2-1124-7B', 'OLMo-2-7B', 7.30, None)]),
}
psz = lambda t, act: (f'{t:.2f}B total, {act:.2f}B active' if act else f'{t:.2f}B dense, all active')

W, H = 1240, 640
px, py, pw, ph = 70, 160, 1140, 330
G = len(BENCH); gw = pw / G; bw = 15; gap = 2
Y = lambda v: py + ph - v / 100 * ph


def bar(x, v, w):
    """bar anchored at the baseline with 4px rounded top corners"""
    y, b, r = Y(v), py + ph, min(4, (py + ph - Y(v)) / 2, w / 2)
    if b - y < 0.5:
        return ''
    return (f'M{x:.1f},{b:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + w - r:.1f} '
            f'Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{b:.1f} Z')


for key, (title, tot, act, tok, me, comps) in CHARTS.items():
    spec = f'{tot:.2f}B total parameters, {act:.2f}B active per token, {tok}'
    series = [(title, psz(tot, act), me, None)] + [(n, psz(t, a_), pub[h], h) for h, n, t, a_ in comps]
    acts = [a_ if a_ else t for _, _, t, a_ in comps]
    bw = {3: 22, 4: 18}.get(len(series), 15)                  # wider bars when fewer models share a group
    s = ['SVGHEAD',
         f'<text x="28" y="40" font-size="21" font-weight="700" fill="{INK}">{esc(title)} against public base models of the same size tier</text>',
         f'<text x="28" y="63" font-size="13" fill="{INK2}"><tspan font-weight="700" fill="{INK}">{act:.2f}B active</tspan> of {tot:.2f}B total per token, '
         f'{esc(tok)}. The models compared are the same size tier and use {min(acts):.2f}B to {max(acts):.2f}B active parameters per token.</text>',
         f'<text x="28" y="81" font-size="11.5" fill="{MUTED}">Same harness for every bar: lm-eval 0.4.13, full test sets, greedy decoding.</text>']
    a = s.append
    lx = 28                                             # legend: one row, swatch + name + spec
    for i, (n, sp, _, _) in enumerate(series):
        a(f'<rect x="{lx}" y="96" width="12" height="12" rx="3" fill="{PAL[i]}"/>')
        t = f'{n}' if i else f'{n} (ours)'
        a(f'<text x="{lx + 18}" y="106.5" font-size="12.5" fill="{INK}" font-weight="{650 if i == 0 else 450}">{esc(t)}</text>')
        a(f'<text x="{lx + 18}" y="122" font-size="10.5" fill="{INK2 if i == 0 else MUTED}" font-weight="{650 if i == 0 else 400}">{esc(sp)}</text>')
        lx += 18 + max(len(t) * 7.1, len(sp) * 5.7) + 26
    for v in range(0, 101, 20):                         # recessive grid, one axis
        a(f'<line x1="{px}" x2="{px + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        a(f'<text x="{px - 10}" y="{Y(v) + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v}</text>')
    a(f'<text x="{px - 46}" y="{py + ph / 2}" font-size="12" fill="{INK2}" text-anchor="middle" transform="rotate(-90 {px - 46} {py + ph / 2})">score (%)</text>')
    sec_start, used, labels = [], set(), []          # our value labels drawn after every bar (z-order)
    for g, (bk, lab, sec) in enumerate(BENCH):
        gx = px + g * gw; x0 = gx + (gw - (len(series) * bw + (len(series) - 1) * gap)) / 2
        if sec:
            sec_start.append((g, sec))
            if g:
                a(f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{py - 6}" y2="{py + ph + 62}" stroke="{AXIS}" stroke-dasharray="3 4"/>')
        if bk == 'avg8':
            a(f'<rect x="{gx + 2:.1f}" y="{py:.1f}" width="{gw - 4:.1f}" height="{ph:.1f}" fill="#f3f2ef"/>')
        for i, (n, _, row, hf) in enumerate(series):
            v = row.get(bk); x = x0 + i * (bw + gap)
            art = (hf and bk == 'humaneval' and v is not None and v < 1 and hf.startswith(ARTIFACT)) or (hf, bk) in GSM_ART
            if art:
                used.add('gsm8k' if bk == 'gsm8k' else 'humaneval')
            if v is None or art:
                a(f'<text x="{x + bw / 2 + 3.5:.1f}" y="{py + ph - 4:.1f}" font-size="10" font-weight="600" fill="{INK2}" text-anchor="start" '
                  f'transform="rotate(-90 {x + bw / 2 + 3.5:.1f} {py + ph - 4:.1f})">n/a</text>')
                continue
            a(f'<path d="{bar(x, v, bw)}" fill="{PAL[i]}"><title>{esc(n)}: {lab} {v:.2f}</title></path>')
            if i == 0:
                labels.append(f'<text x="{x + bw / 2:.1f}" y="{Y(v) - 5:.1f}" font-size="10.5" font-weight="700" fill="{INK}" text-anchor="middle" '
                  f'stroke="{SURF}" stroke-width="3.5" stroke-linejoin="round" paint-order="stroke">{v:.1f}</text>')
        a(f'<text x="{gx + gw / 2:.1f}" y="{py + ph + 20}" font-size="12" font-weight="600" fill="{INK}" text-anchor="middle">{esc(lab)}</text>')
        if bk in SUB:
            a(f'<text x="{gx + gw / 2:.1f}" y="{py + ph + 35}" font-size="10" fill="{MUTED}" text-anchor="middle">{SUB[bk]}</text>')
    s.extend(labels)
    a(f'<line x1="{px}" x2="{px + pw}" y1="{py + ph}" y2="{py + ph}" stroke="{AXIS}"/>')
    ends = [g for g, _ in sec_start[1:]] + [G]
    for (g, sec), e in zip(sec_start, ends):              # section brackets under the axis labels
        x1, x2 = px + g * gw + 8, px + e * gw - 8
        a(f'<path d="M{x1:.1f},{py + ph + 46} v6 H{x2:.1f} v-6" fill="none" stroke="{AXIS}"/>')
        a(f'<text x="{(x1 + x2) / 2:.1f}" y="{py + ph + 68}" font-size="11.5" fill="{INK2}" text-anchor="middle" font-weight="600">{esc(sec)}</text>')
    foot = ['avg8 = mean of HellaSwag, ARC-Challenge, ARC-Easy, PIQA, WinoGrande, BoolQ, OpenBookQA and SciQ (0-shot, acc_norm; WinoGrande, BoolQ acc). '
            'MMLU / MMLU-Pro 5-shot; GSM8K strict match; pass@1 for code.',
            'Public models scored by us with their own tokenizers\' defaults; Epode models without a BOS token.']
    if 'humaneval' in used:
        foot.append('n/a (HumanEval): 0.00-0.61 in this harness, a known prompt-format artifact for that tokenizer family, not a real score.')
    if 'gsm8k' in used:
        foot.append('n/a (GSM8K): Qwen1.5-MoE scores 2.35 under strict match because its answers lack the final period the filter expects, not a real score.')
    if key == 'saga':
        foot.append('Saga 7B is still training: the newest scored weight average (Saga v2-preview). Values above our bars; hover a bar for every value.')
    elif key == 'note':
        foot.append('Epode scores from the released files on Hugging Face (transformers, trust_remote_code). Values above our bars; hover a bar for every value.')
    else:
        foot.append('Epode avg8 tasks re-run from the released files on Hugging Face; MMLU, MMLU-Pro, GSM8K and code: the same weights before export. '
                    'Values above our bars; hover for every value.')
    for j, t in enumerate(foot):
        a(f'<text x="28" y="{py + ph + 100 + j * 16}" font-size="10.5" fill="{MUTED}">{esc(t)}</text>')
    HH = int(py + ph + 100 + (len(foot) - 1) * 16 + 22)            # height follows the number of footnote lines
    s[0] = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{HH}" viewBox="0 0 {W} {HH}" {FONT}>\n'
            f'<rect width="{W}" height="{HH}" fill="{SURF}"/>')
    a('</svg>')
    open(f'reports/charts/bars_{key}.svg', 'w').write('\n'.join(s))
    print('CHART', key, ' '.join(f'{b}:{me.get(b)}' for b, _, _ in BENCH))
