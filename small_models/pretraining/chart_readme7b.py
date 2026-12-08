#!/usr/bin/env python3
"""Two README charts for Epode Saga 7B (2026-11-15), static SVG (GitLab renders it in markdown; no script, no hover).

  results/charts/readme_tokens_vs_avg8.svg  avg8 (8 zero-shot tasks, OLMo protocol) against tokens trained (log x),
                                            marker area = active parameters per token. Saga = the weight average named in
                                            results/data/radar7b_ours.json; public 7B models = the published OLMo-protocol
                                            numbers already used by chart_radar7b_public.py (dict P there, read with ast).
  results/charts/readme_serving_speed_1115.svg   (superseded by chart_serving1121.py) speed-up of our serving engine (hf/serve_epode.py) over vLLM 0.20 with the
                                            Saga plugin, both BF16, same GPU, same checkpoint, same client (vllm bench
                                            serve); ours FP8 (W8A16) as a second bar. Mean of 3 repeats, error bar =
                                            1 standard deviation propagated from both means. Data: reports/serving_review/summary.csv.
Positive control: avg8 of Saga recomputed here must equal the 69.80 of the README table, and the c1 TPOT means must be
the 2.474 / 1.695 / 3.345 ms of reports/fused_moe_7b.md.
usage: chart_readme7b.py   (stdlib only)"""
import ast, csv, json, math, re
from make_report14 import C1, C2, GRAY, INK, INK2, MUTED, GRID, AXIS, SURF, FONT, esc

T8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
P = ast.literal_eval(re.search(r'^P = (\{.*\})$', open('chart_radar7b_public.py').read(), re.M).group(1))
J = json.load(open('results/data/radar7b_ours.json'))
SAGA = sum(J['values'][k] for k in T8) / 8
assert abs(SAGA - {'v_b': 69.80, 'va9_t': 70.22}[J['model']]) < 0.005, SAGA   # positive control (eval pod: v_b README table, va9_t run_va9t.log)
# training tokens as published (model cards / papers); all dense, all ~7B active
TOK = {'Llama 2 7B': 2.0e12, 'OLMo 7B (2024-04)': 2.05e12, 'Falcon-7B': 1.5e12, 'OLMo 7B (2024-07)': 2.75e12, 'MPT-7B': 1.0e12,
       'LLaMA 7B': 1.0e12, 'OLMo 7B (2024-02)': 2.46e12, 'RPJ-INCITE-7B': 1.0e12, 'Pythia 6.9B': 0.3e12}
ACT = {n: 6.9e9 if n == 'Pythia 6.9B' else 7e9 for n in TOK}
PUB = sorted(((n, TOK[n], sum(P[n][k] for k in T8) / 8) for n in TOK), key=lambda r: -r[2])
SAGA_T, SAGA_A = J['tokens_b'] * 1e9, 1.39e9


def head(W, H, title, sub, sub2):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
            f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
            f'<text x="24" y="34" font-size="20" font-weight="700" fill="{INK}">{esc(title)}</text>',
            f'<text x="24" y="57" font-size="13" fill="{INK2}">{esc(sub)}</text>',
            f'<text x="24" y="76" font-size="11.5" fill="{MUTED}">{esc(sub2)}</text>']


# ------------------------------------------------------------------ 1. tokens vs avg8
W, H = 1000, 640
px, py, pw, ph = 80, 132, 540, 390
xr, yr = (10.6, 12.55), (62, 72)
X = lambda t: px + (math.log10(t) - xr[0]) / (xr[1] - xr[0]) * pw
Y = lambda v: py + ph - (v - yr[0]) / (yr[1] - yr[0]) * ph
R = lambda act: 5 + 10 * math.sqrt(act / 7e9)
best = PUB[0]
lo, hi = min(t for _, t, _ in PUB) / SAGA_T, max(t for _, t, _ in PUB) / SAGA_T
s = head(W, H, 'Epode Saga 7B: base-model quality per training token',
         f'Saga: {SAGA:.2f} avg8 after {SAGA_T / 1e9:.0f}B tokens with 1.39B active parameters. The open 7B base models trained on '
         f'{lo:.0f}x to {hi:.0f}x as many tokens with 5x the active parameters.',
         'Same 8 zero-shot tasks and the same scoring rules (OLMo protocol) for every model. Marker area = active parameters per token.')
a = s.append
# legend row under the subtitle
a(f'<circle cx="34" cy="102" r="8" fill="{C1}"/><text x="48" y="106" font-size="12" fill="{INK}" font-weight="650">Epode Saga 7B (ours), MoE 1.39B active</text>')
a(f'<circle cx="326" cy="102" r="8" fill="{GRAY}" fill-opacity="0.5"/><text x="340" y="106" font-size="12" fill="{INK2}">open 7B base model, dense 7B active</text>')
for v in range(62, 73, 2):
    a(f'<line x1="{px}" x2="{px + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
    a(f'<text x="{px - 8}" y="{Y(v) + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v}</text>')
for t, lab in ((5e10, '50B'), (1e11, '100B'), (2e11, '200B'), (5e11, '500B'), (1e12, '1T'), (2e12, '2T')):
    a(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{py}" y2="{py + ph}" stroke="{GRID}"/>')
    a(f'<text x="{X(t):.1f}" y="{py + ph + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">{lab}</text>')
a(f'<line x1="{px}" x2="{px + pw}" y1="{py + ph}" y2="{py + ph}" stroke="{AXIS}"/>')
a(f'<text x="{px + pw / 2}" y="{py + ph + 40}" font-size="12" fill="{INK2}" text-anchor="middle">tokens trained (log scale)</text>')
a(f'<text x="{px - 46}" y="{py + ph / 2}" font-size="12" fill="{INK2}" text-anchor="middle" transform="rotate(-90 {px - 46} {py + ph / 2})">avg8 (%)</text>')
# public models: grey markers; the crowded ones (avg8 >= 69) get a label column right of the plot with leader lines
crowd = [r for r in PUB if r[2] >= 69]
cy0 = Y(crowd[0][2]) - 34
for n, t, v in PUB:
    a(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="{R(ACT[n]):.1f}" fill="{GRAY}" fill-opacity="0.45" stroke="{SURF}" stroke-width="1.5"/>')
for i, (n, t, v) in enumerate(crowd):
    ly = cy0 + 19 * i
    a(f'<polyline points="{X(t):.1f},{Y(v):.1f} {px + pw + 18},{ly - 4:.1f} {px + pw + 26},{ly - 4:.1f}" fill="none" stroke="{GRAY}" stroke-width="0.8"/>')
    a(f'<text x="{px + pw + 30}" y="{ly:.1f}" font-size="11.5" fill="{INK2}">{esc(n)} <tspan font-weight="650">{v:.1f}</tspan>'
      f'<tspan fill="{MUTED}">, {t / 1e12:g}T tokens</tspan></text>')
for n, t, v in PUB:
    if v < 69:
        a(f'<text x="{X(t) + R(ACT[n]) + 6:.1f}" y="{Y(v) + 4:.1f}" font-size="11.5" fill="{INK2}">{esc(n)} <tspan font-weight="650">{v:.1f}</tspan>'
          f'<tspan fill="{MUTED}">, {t / 1e12:g}T</tspan></text>')
# ours: large saturated marker, bold label, gap to the best public model
sx, sy = X(SAGA_T), Y(SAGA)
a(f'<line x1="{sx:.1f}" x2="{X(best[1]):.1f}" y1="{sy:.1f}" y2="{sy:.1f}" stroke="{C1}" stroke-width="1.4" stroke-dasharray="5 4"/>')
a(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{R(SAGA_A) + 5:.1f}" fill="{C1}" stroke="{SURF}" stroke-width="2.5"/>')
a(f'<text x="{sx - 14:.1f}" y="{sy - 40:.1f}" font-size="15" fill="{INK}" font-weight="750">Epode Saga 7B  {SAGA:.2f}</text>')
a(f'<text x="{sx - 14:.1f}" y="{sy - 24:.1f}" font-size="11" fill="{INK2}">1.39B active / 6.93B total, {SAGA_T / 1e9:.0f}B tokens</text>')
a(f'<text x="{sx + 22:.1f}" y="{sy + 24:.1f}" font-size="12.5" fill="{C1}" font-weight="650">{best[1] / SAGA_T:.0f}x fewer tokens than {esc(best[0])}</text>')
a(f'<text x="{sx + 22:.1f}" y="{sy + 40:.1f}" font-size="12" fill="{C1}">avg8 {SAGA - best[2]:+.2f} ({SAGA:.2f} vs {best[2]:.2f})</text>')
a(f'<text x="24" y="{H - 56}" font-size="10.5" fill="{MUTED}">avg8 = HellaSwag, ARC-Challenge, ARC-Easy, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ, 0-shot. Public numbers: OLMo paper (arXiv 2402.00838, '
  f'table 3) and the</text>')
a(f'<text x="24" y="{H - 41}" font-size="10.5" fill="{MUTED}">OLMo-7B-0724 model card (ARC / OBQA unconditional normalisation, HellaSwag / PIQA per-token). Saga: weight average ' + J['model'] + ' (' + str(J['tokens_b']) + 'B tokens) '
  f'rescored in the</text>')
a(f'<text x="24" y="{H - 26}" font-size="10.5" fill="{MUTED}">same protocol; its training continues. Note 0.5B, Verse 1B and Canto 3.3B were scored with another harness and are not plotted.</text>')
a('</svg>')
open('results/charts/readme_tokens_vs_avg8.svg', 'w').write('\n'.join(s))

# ------------------------------------------------------------------ 2. serving speed-up over vLLM
S = {}
for r in csv.DictReader(open('reports/serving_review/summary.csv')):
    S[(r['tag'], r['workload'], r['metric'])] = (float(r['mean']), float(r['std']), int(r['n']))
TAGS = {'bf16': 'epode_bf16_final_rep', 'fp8': 'epode_fp8_final_rep', 'vllm': 'vllm_saga_rep'}
for t, want in (('bf16', 2.474), ('fp8', 1.695), ('vllm', 3.345)):                                 # positive control
    assert abs(S[(TAGS[t], 'c1', 'median_tpot_ms')][0] - want) < 0.0005, t
# (label, workload, metric, lower_is_better)
ROWS = [('Decode latency, concurrency 1', 'c1', 'median_tpot_ms', True),
        ('Decode latency, concurrency 16', 'c16', 'median_tpot_ms', True),
        ('Throughput, concurrency 64', 'c64', 'output_throughput', False),
        ('First token p95, concurrency 64', 'c64', 'p95_ttft_ms', True),
        ('Decode latency, Poisson 16 req/s', 'r16', 'median_tpot_ms', True),
        ('Token gap p95, Poisson 16 req/s', 'r16', 'p95_itl_ms', True),
        ('Decode latency, 3.6k-token prompts, conc. 8', 'long8', 'median_tpot_ms', True)]


def ratio(tag, wl, m, low):
    a_, sa, _ = S[(TAGS[tag], wl, m)]; b_, sb, _ = S[(TAGS['vllm'], wl, m)]
    r = b_ / a_ if low else a_ / b_
    return r, r * math.sqrt((sa / a_) ** 2 + (sb / b_) ** 2), a_, b_


W, H = 1000, 600
lw, px, pw = 300, 330, 560
py, rh = 108, 52
X = lambda v: px + v / 2.5 * pw
s = head(W, H, 'Epode Saga 7B serving: speed-up over vLLM',
         'Our engine (fused Triton MoE kernels, CUDA-graph decode, prefill fused into decode steps) against vLLM 0.20 running the same checkpoint.',
         'One RTX PRO 6000 (96 GB), same client (vllm bench serve, random 512-token prompts, 128 new tokens), mean of 3 runs, bar = 1 std.')
a = s.append
DASH = ' stroke-dasharray="5 4"'
for v in (0, 0.5, 1.0, 1.5, 2.0, 2.5):
    a(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{py - 8}" y2="{py + rh * len(ROWS)}" stroke="{GRID if v != 1 else INK2}" '
      f'stroke-width="{1 if v != 1 else 1.6}"{DASH if v == 1 else ""}/>')
    a(f'<text x="{X(v):.1f}" y="{py + rh * len(ROWS) + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">{v:g}x</text>')
a(f'<text x="{X(1.0):.1f}" y="{py - 14}" font-size="11" fill="{INK2}" text-anchor="middle" font-weight="600">vLLM BF16 = 1x</text>')
a(f'<text x="{px + pw / 2}" y="{py + rh * len(ROWS) + 40}" font-size="12" fill="{INK2}" text-anchor="middle">'
  f'speed-up over vLLM BF16 (higher is better; latency rows = vLLM time / our time)</text>')
for i, (lab, wl, m, low) in enumerate(ROWS):
    y0 = py + i * rh
    a(f'<text x="{lw}" y="{y0 + 22}" font-size="12.5" fill="{INK}" text-anchor="end">{esc(lab)}</text>')
    b = S[(TAGS['vllm'], wl, m)][0]
    unit = 'tok/s' if m == 'output_throughput' else 'ms'
    a(f'<text x="{lw}" y="{y0 + 37}" font-size="10.5" fill="{MUTED}" text-anchor="end">vLLM {b:,.0f} {unit}</text>' if unit == 'tok/s' else
      f'<text x="{lw}" y="{y0 + 37}" font-size="10.5" fill="{MUTED}" text-anchor="end">vLLM {b:.2f} {unit}</text>')
    for j, (tag, col) in enumerate((('bf16', C1), ('fp8', C2))):
        r, sd, v, _ = ratio(tag, wl, m, low)
        yb = y0 + 6 + j * 19
        a(f'<rect x="{px}" y="{yb}" width="{X(r) - px:.1f}" height="16" rx="2" fill="{col}" fill-opacity="{0.95 if tag == "bf16" else 0.8}"/>')
        a(f'<line x1="{X(r - sd):.1f}" x2="{X(r + sd):.1f}" y1="{yb + 8}" y2="{yb + 8}" stroke="{INK}" stroke-width="1.3"/>')
        vt = f'{v:,.0f} tok/s' if unit == 'tok/s' else f'{v:.2f} ms'
        a(f'<text x="{X(r + sd) + 6:.1f}" y="{yb + 12}" font-size="11" fill="{INK}" font-weight="650">{r:.2f}x '
          f'<tspan font-weight="400" fill="{MUTED}">({vt})</tspan></text>')
ly = py + rh * len(ROWS) + 62
a(f'<rect x="{px}" y="{ly - 10}" width="14" height="12" fill="{C1}"/><text x="{px + 20}" y="{ly}" font-size="12" fill="{INK}">ours, BF16 (same precision as vLLM)</text>')
a(f'<rect x="{px + 270}" y="{ly - 10}" width="14" height="12" fill="{C2}" fill-opacity="0.8"/><text x="{px + 290}" y="{ly}" font-size="12" fill="{INK}">ours, FP8 weights (W8A16)</text>')
a(f'<text x="24" y="{H - 39}" font-size="10.5" fill="{MUTED}">Output check: BF16 next-token agreement with vLLM 99.47% (14,204 positions); our FP8 agrees 99.12% with our BF16.</text>')
a(f'<text x="24" y="{H - 24}" font-size="10.5" fill="{MUTED}">Long-prompt row: 3,584-token prompts, 256 new tokens. vLLM FP8 serving is not measured yet.</text>')
a('</svg>')
open('results/charts/readme_serving_speed_1115.svg', 'w').write('\n'.join(s))
print('CHARTS saga avg8 %.2f, best public %s %.2f, %d speed rows' % (SAGA, best[0], best[2], len(ROWS)))
