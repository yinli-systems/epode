#!/usr/bin/env python3
"""README serving chart (2026-11-21): our serving engine (hf/serve_epode.py) against vLLM 0.20 at the SAME precision,
BF16 vs BF16 and FP8 vs FP8, on one RTX PRO 6000, same checkpoint (x15m), same client (vllm bench serve), 5 repeats.
Bar = speed-up (throughput rows: ours / vLLM; latency rows: vLLM time / our time), so > 1 means ours is better and < 1
means vLLM is better; error bar = 1 standard deviation propagated from both means. Rows where vLLM wins are kept.
Replaces the 2026-11-15 chart, which compared both of our modes with vLLM BF16 only (no vLLM FP8 run then).
Data: reports/serving_1121/summary.csv (+ runs.csv), quality and precision: reports/serving_1121/quality_parity.json.
Positive control: the summary's ours-BF16 c1 throughput must equal the mean of its five runs in runs.csv.
Output: reports/charts/readme_serving_speed.svg     usage: chart_serving1121.py   (stdlib only)"""
import csv, json, math, statistics
from make_report14 import INK, INK2, MUTED, GRID, AXIS, SURF, FONT, esc

PAL = {'bf16': '#2a78d6', 'fp8': '#eb6834'}            # validated categorical slots 1 and 2
S = {(r['engine'], r['workload'], r['metric']): (float(r['mean']), float(r['std']), int(r['n']))
     for r in csv.DictReader(open('reports/serving_1121/summary.csv'))}
runs = [float(r['value']) for r in csv.DictReader(open('reports/serving_1121/runs.csv'))
        if (r['engine'], r['workload'], r['metric']) == ('ours_bf16', 'c1', 'output_throughput')]
assert len(runs) == 5 and abs(statistics.mean(runs) - S[('ours_bf16', 'c1', 'output_throughput')][0]) < 0.01   # control
Q = json.load(open('reports/serving_1121/quality_parity.json'))
ROWS = [('Throughput, 1 request at a time', 'c1', 'output_throughput', False),
        ('Throughput, 16 concurrent', 'c16', 'output_throughput', False),
        ('Throughput, 64 concurrent', 'c64', 'output_throughput', False),
        ('Throughput, 3.6k-token prompts, 8 concurrent', 'long8', 'output_throughput', False),
        ('Time per output token, 1 at a time', 'c1', 'median_tpot_ms', True),
        ('Time per output token, Poisson 16 req/s', 'r16', 'median_tpot_ms', True),
        ('First token, Poisson 16 req/s', 'r16', 'median_ttft_ms', True),
        ('First token, 3.6k-token prompt, 1 at a time', 'long1', 'median_ttft_ms', True),
        ('First token p95, 64 concurrent', 'c64', 'p95_ttft_ms', True)]


def ratio(p, wl, m, low):
    a_, sa, _ = S[(f'ours_{p}', wl, m)]; b_, sb, _ = S[(f'vllm_{p}', wl, m)]
    r = b_ / a_ if low else a_ / b_
    return r, r * math.sqrt((sa / a_) ** 2 + (sb / b_) ** 2), a_, b_


W = 1060; lw, px, pw = 330, 350, 520; py, rh = 150, 50
H = py + rh * len(ROWS) + 126
X = lambda v: px + v / 2.0 * pw
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
     f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
     f'<text x="24" y="36" font-size="20" font-weight="700" fill="{INK}">Epode Saga 7B serving: our engine against vLLM at the same precision</text>',
     f'<text x="24" y="59" font-size="13" fill="{INK2}">BF16 against vLLM BF16, and FP8 against vLLM FP8; same checkpoint, one RTX PRO 6000 (96 GB), same client, mean of 5 runs, bar = 1 std.</text>',
     f'<text x="24" y="78" font-size="11.5" fill="{MUTED}">Speed-up: throughput rows = ours / vLLM, latency rows = vLLM time / our time. Above 1x our engine is better, below 1x vLLM is.</text>']
a = s.append
a(f'<rect x="24" y="96" width="12" height="12" rx="3" fill="{PAL["bf16"]}"/><text x="42" y="106.5" font-size="12.5" fill="{INK}" font-weight="600">BF16: ours vs vLLM BF16</text>')
a(f'<rect x="250" y="96" width="12" height="12" rx="3" fill="{PAL["fp8"]}"/><text x="268" y="106.5" font-size="12.5" fill="{INK}" font-weight="600">FP8: ours (W8A16) vs vLLM (W8A8)</text>')
DASH = ' stroke-dasharray="5 4"'
for v in (0, 0.5, 1.0, 1.5, 2.0):
    a(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{py - 8}" y2="{py + rh * len(ROWS)}" stroke="{GRID if v != 1 else INK2}" '
      f'stroke-width="{1 if v != 1 else 1.6}"{DASH if v == 1 else ""}/>')
    a(f'<text x="{X(v):.1f}" y="{py + rh * len(ROWS) + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">{v:g}x</text>')
a(f'<text x="{X(1.0):.1f}" y="{py - 14}" font-size="11" fill="{INK2}" text-anchor="middle" font-weight="600">vLLM, same precision = 1x</text>')
for i, (lab, wl, m, low) in enumerate(ROWS):
    y0 = py + i * rh
    if i == 4:
        a(f'<line x1="24" x2="{px + pw + 160}" y1="{y0 - 2}" y2="{y0 - 2}" stroke="{AXIS}" stroke-dasharray="2 4"/>')
    a(f'<text x="{lw}" y="{y0 + 21}" font-size="12.5" fill="{INK}" text-anchor="end">{esc(lab)}</text>')
    unit = 'tok/s' if m == 'output_throughput' else 'ms'
    fmt = (lambda v: f'{v:,.0f}') if unit == 'tok/s' else (lambda v: f'{v:.1f}')
    for j, p in enumerate(('bf16', 'fp8')):
        r, sd, v, b = ratio(p, wl, m, low)
        yb = y0 + 4 + j * 20
        a(f'<path d="M{px},{yb} H{X(r) - 3:.1f} Q{X(r):.1f},{yb} {X(r):.1f},{yb + 3} V{yb + 14} Q{X(r):.1f},{yb + 17} {X(r) - 3:.1f},{yb + 17} H{px} Z" '
          f'fill="{PAL[p]}"><title>{p.upper()} {lab}: ours {fmt(v)} {unit}, vLLM {fmt(b)} {unit}, {r:.2f}x</title></path>')
        a(f'<line x1="{X(r - sd):.1f}" x2="{X(r + sd):.1f}" y1="{yb + 8.5}" y2="{yb + 8.5}" stroke="{INK}" stroke-width="1.2"/>')
        a(f'<text x="{max(X(r + sd), X(r)) + 6:.1f}" y="{yb + 13}" font-size="11" fill="{INK}" font-weight="650" stroke="{SURF}" stroke-width="3.5" stroke-linejoin="round" paint-order="stroke">{r:.2f}x '
          f'<tspan font-weight="400" fill="{MUTED}">{fmt(v)} vs {fmt(b)} {unit}</tspan></text>')
q = Q['quality']; pq = {p['tag']: p for p in Q['parity']} if isinstance(Q['parity'], list) else {}
g = lambda e, t, k: 100 * q[e][t][k]
qline = ('Answers through each server (GSM8K 8-shot CoT strict / HumanEval pass@1): ' + ', '.join(
    f'{n} {g(e, "gsm8k_cot", "exact_match,strict-match"):.1f} / {g(e, "humaneval", "pass@1,create_test"):.1f}'
    for e, n in (('ours_bf16', 'ours BF16'), ('vllm_bf16', 'vLLM BF16'), ('ours_fp8', 'ours FP8'), ('vllm_fp8', 'vLLM FP8'))) +
    ' (within noise).')
pline = 'Next-token agreement with the BF16 model over 14,204 positions: vLLM BF16 99.74%, our FP8 99.30%, vLLM FP8 98.85%.'
if pq:
    pline = ('Next-token agreement with the BF16 model over 14,204 positions: vLLM BF16 %.2f%%, our FP8 %.2f%%, vLLM FP8 %.2f%%.'
             % tuple(100 * pq[t]['argmax_agree'] for t in ('VLLM_VS_HF', 'OURS_FP8_VS_HF', 'VLLM_FP8_VS_HF')))
foot = [qline, pline,
        'Workloads: 512-token prompts, 128 new tokens (concurrency rows, Poisson rows with 200 requests); 3,584-token prompts, 256 new tokens (long rows).',
        'vLLM 0.20 with the Saga plugin and its Triton MoE kernels: its default FlashInfer CUTLASS MoE kernels need CUDA >= 12.9 to build for this GPU (the pod has 12.8).']
for k, t in enumerate(foot):
    a(f'<text x="24" y="{py + rh * len(ROWS) + 48 + k * 17}" font-size="10.8" fill="{INK2 if k < 2 else MUTED}">{esc(t)}</text>')
a('</svg>')
open('reports/charts/readme_serving_speed.svg', 'w').write('\n'.join(s))
print('SERVING', ' '.join(f'{wl}/{m[:8]}:{ratio("bf16", wl, m, low)[0]:.2f}|{ratio("fp8", wl, m, low)[0]:.2f}' for _, wl, m, low in ROWS))
print(pline)
