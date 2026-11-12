#!/usr/bin/env python3
"""Epode Saga 7B charts (2026-11-12).

  reports/charts/saga7b_tokens_vs_avg8.svg   7B-class MoE base models: avg8 against tokens trained (log x), marker area =
                                             active parameters. Only models scored with our harness on identical items.
  reports/charts/saga7b_training.svg         Saga 7B by training step: avg8 (top) and held-out BPB (bottom), with the
                                             changes made during the run.
Data: reports/data/saga7b_history.json (ours), reports/data/baselines14.json + train_budget.json (public models).
usage: chart_saga7b.py
"""
import json, math
from make_report14 import C1, C2, GRAY, INK, INK2, MUTED, GRID, AXIS, SURF, FONT, esc

T8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
H = json.load(open('reports/data/saga7b_history.json'))
B = json.load(open('reports/data/baselines14.json')); TB = json.load(open('reports/data/train_budget.json'))['models']
tok = lambda s: 1048576 * (2 * s - 2512) if s > 2512 else 1048576 * s
avg = lambda r: r['avg8_only'] if 'avg8_only' in r else sum(r[t] for t in T8) / 8
SUB = sorted((int(s), avg(r)) for s, r in H['subset'].items())
FULL = sorted((int(s), avg(r)) for s, r in H['full'].items())
ACT, TOT = 1.39e9, 6.93e9
LAST_S, LAST_V = FULL[-1]
VL = max(H['val']['N'], key=int)
OL = B['allenai__OLMoE-1B-7B-0125']; OLT = TB['allenai__OLMoE-1B-7B-0125']

def head(W, Hh, title, sub, sub2):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{Hh}" viewBox="0 0 {W} {Hh}" {FONT}>',
            f'<rect width="{W}" height="{Hh}" fill="{SURF}"/>',
            f'<text x="24" y="32" font-size="19" font-weight="700" fill="{INK}">{esc(title)}</text>',
            f'<text x="24" y="54" font-size="12.5" fill="{INK2}">{esc(sub)}</text>',
            f'<text x="24" y="72" font-size="11.5" fill="{MUTED}">{esc(sub2)}</text>']

# ---------------------------------------------------------------- 1. tokens vs avg8
W, Hh = 1080, 670
px, py, pw, ph = 90, 110, 760, 410
xr, yr = (9.5, 13.2), (52, 72)
X = lambda t: px + (math.log10(t) - xr[0]) / (xr[1] - xr[0]) * pw
Y = lambda v: py + ph - (v - yr[0]) / (yr[1] - yr[0]) * ph
R = lambda act: 4 + 12 * math.sqrt(act / 1.39e9)
ratio = OLT['tokens'] / tok(LAST_S)
s = head(W, Hh, '7B-class MoE base models: avg8 vs tokens trained',
         f'Epode Saga 7B: {LAST_V:.2f} after {tok(LAST_S) / 1e9:.1f}B tokens. OLMoE-1B-7B: {OL["avg8"]:.2f} after {ratio:.0f}x as many. Planned run: about {tok(96000) / 1e9:.0f}B tokens.',
         'Same harness, same items for every model. Marker area = active parameters per token.')
a = s.append
for v in range(52, 73, 4):
    a(f'<line x1="{px}" x2="{px + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
    a(f'<text x="{px - 8}" y="{Y(v) + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v}</text>')
for t, lab in ((3e9, '3B'), (1e10, '10B'), (3e10, '30B'), (1e11, '100B'), (3e11, '300B'), (1e12, '1T'), (3e12, '3T'), (1e13, '10T')):
    a(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{py}" y2="{py + ph}" stroke="{GRID}"/>')
    a(f'<text x="{X(t):.1f}" y="{py + ph + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">{lab}</text>')
a(f'<line x1="{px}" x2="{px + pw}" y1="{py + ph}" y2="{py + ph}" stroke="{AXIS}"/>')
a(f'<text x="{px + pw / 2}" y="{py + ph + 40}" font-size="12" fill="{INK2}" text-anchor="middle">tokens trained (log scale)</text>')
a(f'<text x="{px - 50}" y="{py + ph / 2}" font-size="12" fill="{INK2}" text-anchor="middle" transform="rotate(-90 {px - 50} {py + ph / 2})">avg8 (8 zero-shot tasks, %)</text>')
# planned budget band
a(f'<rect x="{X(tok(LAST_S)):.1f}" y="{py}" width="{X(tok(96000)) - X(tok(LAST_S)):.1f}" height="{ph}" fill="{C2}" fill-opacity="0.06"/>')
a(f'<text x="{(X(tok(LAST_S)) + X(tok(96000))) / 2:.1f}" y="{py + ph - 10}" font-size="10.5" fill="{C2}" text-anchor="middle" font-weight="600">rest of the planned run (to step 96,000)</text>')
# our trajectory: 150-item subsets (thin, hollow), full-item points (solid, labelled)
pts = ' '.join(f'{X(tok(st)):.1f},{Y(v):.1f}' for st, v in SUB)
a(f'<polyline points="{pts}" fill="none" stroke="{C2}" stroke-opacity="0.45" stroke-width="2"/>')
for st, v in SUB:
    a(f'<circle cx="{X(tok(st)):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{SURF}" stroke="{C2}" stroke-width="2"><title>step {st}, {tok(st) / 1e9:.1f}B tokens: avg8 {v:.2f} (150 items per task)</title></circle>')
for st, v in FULL:
    a(f'<circle cx="{X(tok(st)):.1f}" cy="{Y(v):.1f}" r="{R(ACT) if st == LAST_S else 6:.1f}" fill="{C2}" stroke="{SURF}" stroke-width="2"><title>step {st}, {tok(st) / 1e9:.1f}B tokens: avg8 {v:.2f} (every item)</title></circle>')
a(f'<text x="{X(tok(LAST_S)) + 20:.1f}" y="{Y(LAST_V) + 30:.1f}" font-size="12.5" fill="{INK}" font-weight="700">Epode Saga 7B <tspan>{LAST_V:.2f}</tspan></text>')
a(f'<text x="{X(tok(LAST_S)) + 20:.1f}" y="{Y(LAST_V) + 44:.1f}" font-size="10.5" fill="{MUTED}">{ACT / 1e9:.2f}B active / {TOT / 1e9:.2f}B total, step {LAST_S:,} (two-worker mean), {tok(LAST_S) / 1e9:.1f}B tok</text>')
# OLMoE
ox, oy = X(OLT['tokens']), Y(OL['avg8'])
a(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="{R(OLT["active"]):.1f}" fill="{C1}" fill-opacity="0.55" stroke="{SURF}" stroke-width="2"><title>OLMoE-1B-7B-0125: avg8 {OL["avg8"]:.2f}, 5.03T tokens</title></circle>')
a(f'<text x="{ox - 20:.1f}" y="{oy + 4:.1f}" font-size="11.5" fill="{INK2}" text-anchor="end">OLMoE-1B-7B-0125 <tspan font-weight="700">{OL["avg8"]:.2f}</tspan></text>')
a(f'<text x="{ox - 20:.1f}" y="{oy + 18:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="end">{OLT["active"] / 1e9:.2f}B active / 6.92B total, 5.0T tok</text>')
# gap annotation
yb = Y(OL['avg8']) - 32; x0, x1 = X(tok(LAST_S)) + 14, ox - 16
a(f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{yb:.1f}" y2="{yb:.1f}" stroke="{INK2}" stroke-width="1.2" stroke-dasharray="4 3"/>')
for xx in (x0, x1):
    a(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{yb - 5:.1f}" y2="{yb + 5:.1f}" stroke="{INK2}" stroke-width="1.2"/>')
a(f'<text x="{(x0 + x1) / 2:.1f}" y="{yb - 8:.1f}" font-size="12" fill="{INK}" text-anchor="middle" font-weight="650">{ratio:.0f}x the tokens, {OL["avg8"] - LAST_V:+.2f} avg8</text>')
# legend
lx, ly = px + pw + 30, py + 10
a(f'<circle cx="{lx + 8}" cy="{ly}" r="7" fill="{C2}"/><text x="{lx + 22}" y="{ly + 4}" font-size="12" fill="{INK}" font-weight="650">Epode Saga 7B, every item</text>')
a(f'<circle cx="{lx + 8}" cy="{ly + 24}" r="5" fill="{SURF}" stroke="{C2}" stroke-width="2"/><text x="{lx + 22}" y="{ly + 28}" font-size="12" fill="{INK2}">ours, 150 items per task</text>')
a(f'<circle cx="{lx + 8}" cy="{ly + 48}" r="7" fill="{C1}" fill-opacity="0.55"/><text x="{lx + 22}" y="{ly + 52}" font-size="12" fill="{INK2}">public MoE base model</text>')
a(f'<text x="{lx}" y="{ly + 88}" font-size="11.5" fill="{INK2}" font-weight="600">active params</text>')
yy = ly + 112
for act in (0.5e9, 1.0e9, 1.39e9):
    r = R(act)
    a(f'<circle cx="{lx + 16}" cy="{yy:.1f}" r="{r:.1f}" fill="none" stroke="{GRAY}" stroke-width="1.5"/><text x="{lx + 40}" y="{yy + 4:.1f}" font-size="11" fill="{INK2}">{act / 1e9:g}B</text>')
    yy += 2 * r + 12
a(f'<text x="24" y="{Hh - 64}" font-size="10.5" fill="{MUTED}">avg8 = mean of HellaSwag, ARC-E, ARC-C, PIQA, WinoGrande, BoolQ, OBQA, SciQ (lm-eval 0.4.13, 0-shot; acc_norm except WinoGrande and BoolQ).</text>')
a(f'<text x="24" y="{Hh - 49}" font-size="10.5" fill="{MUTED}">Our tokens: 1.05M per step per worker, one worker until step 2,512, two after. '
  f'Step 15,000: HellaSwag on worker 0, the rest on worker 1. Step {LAST_S:,}: mean of the two workers\' weights.</text>')
a(f'<text x="24" y="{Hh - 34}" font-size="10.5" fill="{MUTED}">Left out: ibm-research moe-7b-1b-active (avg8 70.05, no stated token count); LFM2-8B-A1B (released only post-trained).</text>')
a(f'<text x="24" y="{Hh - 19}" font-size="10.5" fill="{MUTED}">Dense 7B-20B models have no avg8 from our harness yet; their published scores use other shots and scoring (reports/competitors_7b_21b.md).</text>')
a('</svg>')
open('reports/charts/saga7b_tokens_vs_avg8.svg', 'w').write('\n'.join(s))

# ---------------------------------------------------------------- 2. training curves
W, Hh = 1080, 760
px, pw = 90, 880
pA, hA = 110, 250          # avg8 panel
pB, hB = 430, 230          # BPB panel
xr = (2000, 16500)
X = lambda st: px + (st - xr[0]) / (xr[1] - xr[0]) * pw
s = head(W, Hh, 'Epode Saga 7B during training',
         f'avg8 rose from {SUB[0][1]:.1f} at step 3,000 to {LAST_V:.2f} at step {LAST_S:,}; held-out BPB fell from {H["val"]["N"]["3000"]:.3f} (step 3,000) to {H["val"]["N"][VL]:.3f} (step {int(VL):,}).',
         'Top: avg8. Bottom: bits per byte on 7 held-out domains (lower is better). Dashed lines: changes made during the run.')
a = s.append
for x in range(4000, 16001, 2000):
    a(f'<line x1="{X(x):.1f}" x2="{X(x):.1f}" y1="{pA}" y2="{pA + hA}" stroke="{GRID}"/><line x1="{X(x):.1f}" x2="{X(x):.1f}" y1="{pB}" y2="{pB + hB}" stroke="{GRID}"/>')
    a(f'<text x="{X(x):.1f}" y="{pB + hB + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">{x:,}</text>')
a(f'<text x="{px + pw / 2}" y="{pB + hB + 40}" font-size="12" fill="{INK2}" text-anchor="middle">training step (tokens: 1.05M x (2 x step - 2,512); step 16,000 = 30.9B)</text>')
for st, lab in sorted(H['events'].items(), key=lambda kv: int(kv[0])):
    xx = X(int(st))
    a(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{pA - 6}" y2="{pB + hB}" stroke="{INK2}" stroke-width="1" stroke-dasharray="3 3"/>')
a(f'<text x="{X(13500) - 6:.1f}" y="{pA - 10}" font-size="10.5" fill="{INK2}" text-anchor="end">13,500: peak LR 3e-3 to 2.4e-3</text>')
a(f'<text x="{X(14500) + 4:.1f}" y="{pA - 22}" font-size="10.5" fill="{INK2}">14,500: mix v3, letter-balanced MC, LR anneal</text>')
a(f'<text x="{X(15500) + 4:.1f}" y="{pA - 10}" font-size="10.5" fill="{INK2}">15,500: mix v4</text>')
# panel A
yA = (52, 64); YA = lambda v: pA + hA - (v - yA[0]) / (yA[1] - yA[0]) * hA
for v in range(52, 65, 2):
    a(f'<line x1="{px}" x2="{px + pw}" y1="{YA(v):.1f}" y2="{YA(v):.1f}" stroke="{GRID}"/><text x="{px - 8}" y="{YA(v) + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v}</text>')
a(f'<line x1="{px}" x2="{px + pw}" y1="{pA + hA}" y2="{pA + hA}" stroke="{AXIS}"/>')
a(f'<text x="{px - 50}" y="{pA + hA / 2}" font-size="12" fill="{INK2}" text-anchor="middle" transform="rotate(-90 {px - 50} {pA + hA / 2})">avg8 (%)</text>')
a(f'<polyline points="{" ".join(f"{X(st):.1f},{YA(v):.1f}" for st, v in SUB)}" fill="none" stroke="{C2}" stroke-opacity="0.45" stroke-width="2"/>')
for st, v in SUB:
    a(f'<circle cx="{X(st):.1f}" cy="{YA(v):.1f}" r="4.5" fill="{SURF}" stroke="{C2}" stroke-width="2"><title>step {st}: avg8 {v:.2f} (150 items per task)</title></circle>')
for st, v in FULL:
    a(f'<circle cx="{X(st):.1f}" cy="{YA(v):.1f}" r="6.5" fill="{C2}" stroke="{SURF}" stroke-width="2"><title>step {st}: avg8 {v:.2f} (every item)</title></circle>')
    a(f'<text x="{X(st):.1f}" y="{YA(v) - 12:.1f}" font-size="11.5" fill="{INK}" font-weight="700" text-anchor="middle">{v:.2f}</text>')
a(f'<circle cx="{px + 14}" cy="{pA + 16}" r="6" fill="{C2}"/><text x="{px + 26}" y="{pA + 20}" font-size="11.5" fill="{INK}">every item</text>')
a(f'<circle cx="{px + 114}" cy="{pA + 16}" r="4.5" fill="{SURF}" stroke="{C2}" stroke-width="2"/><text x="{px + 126}" y="{pA + 20}" font-size="11.5" fill="{INK2}">150 items per task (about +-1.5)</text>')
# panel B
yB = (0.80, 1.00); YB = lambda v: pB + hB - (v - yB[0]) / (yB[1] - yB[0]) * hB
for v in (0.80, 0.84, 0.88, 0.92, 0.96, 1.00):
    a(f'<line x1="{px}" x2="{px + pw}" y1="{YB(v):.1f}" y2="{YB(v):.1f}" stroke="{GRID}"/><text x="{px - 8}" y="{YB(v) + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v:.2f}</text>')
a(f'<line x1="{px}" x2="{px + pw}" y1="{pB + hB}" y2="{pB + hB}" stroke="{AXIS}"/>')
a(f'<text x="{px - 56}" y="{pB + hB / 2}" font-size="12" fill="{INK2}" text-anchor="middle" transform="rotate(-90 {px - 56} {pB + hB / 2})">held-out BPB</text>')
for w, col, lab in (('N', C2, 'worker 0'), ('M', C1, 'worker 1')):
    vv = sorted((int(k), v) for k, v in H['val'][w].items() if xr[0] <= int(k) <= xr[1])
    a(f'<polyline points="{" ".join(f"{X(st):.1f},{YB(v):.1f}" for st, v in vv)}" fill="none" stroke="{col}" stroke-width="2"/>')
    for st, v in vv:
        a(f'<circle cx="{X(st):.1f}" cy="{YB(v):.1f}" r="8" fill="transparent"><title>{lab}, step {st}: BPB {v:.4f}</title></circle>')
    lst, lv = vv[-1]
    a(f'<text x="{X(lst) + 10:.1f}" y="{YB(lv) + (14 if w == "M" else -6):.1f}" font-size="11.5" fill="{INK}" font-weight="{"700" if w == "N" else "500"}">{lab} {lv:.4f}</text>')
a(f'<text x="24" y="{Hh - 34}" font-size="10.5" fill="{MUTED}">Held-out domains: code_doc, code_py, edu_en, math, math_web, wiki_en, wiki_zh. The drop at 14,000 follows the LR change at 13,500.</text>')
a(f'<text x="24" y="{Hh - 19}" font-size="10.5" fill="{MUTED}">Step 15,000 avg8: HellaSwag scored on worker 0, the other tasks on worker 1. Step 15,500: mean of the two workers\' weights (worker 0 alone 61.67, worker 1 alone 61.84).</text>')
a('</svg>')
open('reports/charts/saga7b_training.svg', 'w').write('\n'.join(s))
print('wrote saga7b_tokens_vs_avg8.svg, saga7b_training.svg', FULL, f'ratio {ratio:.0f}')
