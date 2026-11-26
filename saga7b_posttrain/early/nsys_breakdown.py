"""Where does the GPU time go? Breakdown of an nsys capture (sqlite export) for the FP4 training benchmarks (2026-11-26).
Reports: capture wall time, GPU busy time (union of kernel intervals; idle = CPU / launch / sync bound), kernel time per category
(FP4 / FP8 / BF16 GEMM, RHT, quantise, attention, norm, softmax-CE, optimizer, MoE routing, elementwise, memcpy/memset),
the top kernels, and the GPU time inside each NVTX range (fwd / bwd / opt, by launch correlation).
usage: nsys_breakdown.py capture.sqlite [label]   prints a text table and NSYSBREAK {json}"""
import json, os, re, sqlite3, sys
from collections import defaultdict
db = sqlite3.connect(sys.argv[1]); label = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]
S = dict(db.execute('select id, value from StringIds'))
K = [(s, e, S.get(n, '?'), c) for s, e, n, c in db.execute('select start, end, demangledName, correlationId from CUPTI_ACTIVITY_KIND_KERNEL')]
tabs = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
M = []
for t in ('CUPTI_ACTIVITY_KIND_MEMCPY', 'CUPTI_ACTIVITY_KIND_MEMSET'):
    if t in tabs: M += [(s, e, t.split('_')[-1].lower()) for s, e in db.execute(f'select start, end from {t}')]
CATS = [  # first match wins
    ('rht', r'rht|hadamard'),
    ('gemm_fp4', r'(xf4|e2m1|nvfp4).*gemm|gemm.*(xf4|e2m1|block_scaled_ue4m3)'),
    ('gemm_fp8', r'(ue8m0xf8|e4m3|e5m2|f8).*gemm|gemm.*(ue8m0|xf8|f8f6f4)'),
    ('attention', r'sdpa|fmha|flash|attn|dot_do_o|convert_dq|softmax_stats'),
    ('gemm_bf16', r'gemm|nvjet|xmma|cutlass|cublas|sm\d+_.*tensorop'),
    ('quantize', r'quantiz|cast_|amax|fp8|fp4|mxfp8|scale'),
    ('norm', r'rmsnorm|layernorm|layer_norm|rms_norm'),
    ('softmax_ce', r'softmax|cross_entropy|nll_loss|log_softmax|logsumexp'),
    ('optimizer', r'multi_tensor|adam|optimizer'),
    ('moe_route', r'permut|moe|topk|sort|scatter|bincount|gather|index|cumsum|router'),
    ('swiglu_act', r'swiglu|silu|gelu|glu'),
    ('elementwise', r'elementwise|vectorized|reduce|copy|fill|cat|add|mul'),
]


def cat(name):
    n = name.lower()
    for c, rx in CATS:
        if re.search(rx, n): return c
    return 'other'


iv = sorted([(s, e) for s, e, _, _ in K] + [(s, e) for s, e, _ in M])
t0, t1 = iv[0][0], max(e for _, e in iv); busy = 0; cs, ce = iv[0]
for s, e in iv[1:]:
    if s > ce: busy += ce - cs; cs, ce = s, e
    else: ce = max(ce, e)
busy += ce - cs; wall = t1 - t0
bycat = defaultdict(int); byname = defaultdict(lambda: [0, 0])
for s, e, n, _ in K:
    bycat[cat(n)] += e - s; byname[n][0] += e - s; byname[n][1] += 1
for s, e, t in M: bycat['mem_' + t] += e - s
ksum = sum(bycat.values())
# NVTX projection: kernel -> runtime launch (correlationId) -> innermost enclosing NVTX push/pop range on the same thread
rng = defaultdict(int)
if os.environ.get('NONVTX') != '1' and 'NVTX_EVENTS' in tabs and 'CUPTI_ACTIVITY_KIND_RUNTIME' in tabs:   # NONVTX=1: skip (slow on big captures)
    ev = [(s, e, t or S.get(ti, ''), g) for s, e, t, ti, g in db.execute('select start, end, text, textId, globalTid from NVTX_EVENTS where end is not null')]
    rt = {c: (s, g) for s, c, g in db.execute('select start, correlationId, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME')}
    for s, e, n, c in K:
        if c not in rt: continue
        ls, g = rt[c]; best = None
        for a, b, t, gg in ev:
            if gg == g and a <= ls <= b and (best is None or b - a < best[1] - best[0]): best = (a, b, t)
        rng[best[2] if best else '(none)'] += e - s
ms = lambda v: v / 1e6
print(f'== {label}: capture {ms(wall):.1f} ms, GPU busy {ms(busy):.1f} ms ({100 * busy / wall:.1f}%), idle {100 * (1 - busy / wall):.1f}%')
print(f'{"category":14s} {"ms":>9s} {"% of kernel time":>17s}')
for c, v in sorted(bycat.items(), key=lambda kv: -kv[1]): print(f'{c:14s} {ms(v):9.1f} {100 * v / ksum:16.1f}%')
print('top kernels:')
top = sorted(byname.items(), key=lambda kv: -kv[1][0])[:22]
for n, (v, c) in top: print(f'  {100 * v / ksum:5.1f}%  {ms(v):8.1f} ms  x{c:<5d} [{cat(n)}] {n[:150]}')
if rng:
    print('GPU time by NVTX range:', {k: f'{ms(v):.1f} ms' for k, v in sorted(rng.items(), key=lambda kv: -kv[1])})
print('NSYSBREAK', json.dumps(dict(label=label, wall_ms=round(ms(wall), 1), busy_pct=round(100 * busy / wall, 1),
                                   cat_pct={c: round(100 * v / ksum, 1) for c, v in bycat.items()},
                                   nvtx_ms={k: round(ms(v), 1) for k, v in rng.items()},
                                   top=[(round(100 * v / ksum, 1), cat(n), n[:120]) for n, (v, c) in top[:12]])))
