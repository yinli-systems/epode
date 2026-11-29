#!/usr/bin/env python3
"""Honest MFU / utilisation report for one pair-mode run.

1. Model FLOPs per token from the config, per component (attention projections, attention core with the real sliding
   window, dense FFN, shared expert, routed experts, router, LM head), counted as fwd + 2x bwd (the standard 6N rule;
   attention core: fwd 4*hd*keys per head, bwd 2.5x fwd as in FlashAttention).
2. MFU against (a) the NVIDIA datasheet dense peak and (b) the peak this GPU actually reaches under its 1100 W power cap
   (bench/peak_bench.py: large square GEMM, both GPUs loaded).
3. With --trace (torch profiler chrome trace of rank 0, KF_PROFILE_AT): GPU busy vs idle time (union of kernel
   intervals), time and achieved TFLOP/s per kernel class, NCCL time not hidden behind compute.
usage: mfu_report.py --cfg CFG --tok-s TOK/S [--gpus 2] [--peak PEAK.json] [--trace TRACE.json --steps 4 --tokens-step N]
"""
import argparse, collections, json

DATASHEET = dict(bf16=2250e12, fp8=4500e12)   # B300 dense (no sparsity) per GPU, NVIDIA HGX B300 datasheet


def flops(c):
    """-> dict component -> (fwd FLOPs per token, train FLOPs per token, dominant precision)."""
    d, L, nd, hd = c['d'], c['n_layer'], c['n_dense'], c['head_dim']
    nh, nkv, S, W = c['n_head'], c['n_kv'], c['seq'], c['window']
    glob = [i for i in range(L) if i % c['global_every'] == c['global_every'] - 1 or i == L - 1]
    ng = len(glob)
    keys_glob = (S + 1) / 2                                          # causal, mean keys per query
    keys_loc = (W * (W + 1) / 2 + (S - W) * W) / S                   # causal sliding window
    nm = L - nd
    r = {}
    r['attn_proj'] = 2 * d * (2 * nh * hd + 2 * nkv * hd + nh * hd) * L  # qg (q+gate), kv, o
    core = 4 * hd * nh * (ng * keys_glob + (L - ng) * keys_loc)
    r['dense_ffn'] = 2 * 3 * d * c['dense_ff'] * nd
    r['shared_expert'] = 2 * 3 * d * c['shared_ff'] * nm
    r['routed_experts'] = 2 * 3 * d * c['exp_ff'] * c['top_k'] * nm
    r['router'] = 2 * d * c['n_exp'] * nm
    r['lm_head'] = 2 * d * c['vocab']
    out = {k: (v, 3 * v) for k, v in r.items()}
    out['attn_core'] = (core, 3.5 * core)                           # FA bwd = 2.5x fwd
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True); ap.add_argument('--tok-s', type=float, required=True)
    ap.add_argument('--gpus', type=int, default=2); ap.add_argument('--peak')
    ap.add_argument('--trace'); ap.add_argument('--steps', type=int, default=4); ap.add_argument('--tokens-step', type=int)
    a = ap.parse_args()
    c = json.load(open(a.cfg)); f = flops(c)
    tot_train = sum(v[1] for v in f.values())
    six_n = 6 * sum(f[k][0] for k in f if k != 'attn_core') / 2 + 3 * f['attn_core'][0]   # 6N + 12*h*hd*keys convention
    print(f'== FLOPs per token ({a.cfg.split("/")[-1]})')
    for k, (fw, tr) in sorted(f.items(), key=lambda kv: -kv[1][1]):
        print(f'  {k:16s} fwd {fw/1e9:7.3f} GF  train {tr/1e9:7.3f} GF  {100*tr/tot_train:5.1f}%')
    print(f'  total train {tot_train/1e9:.3f} GF/token (6N+attention convention {six_n/1e9:.3f} GF)')
    per_gpu = a.tok_s / a.gpus * six_n
    print(f'== achieved {per_gpu/1e12:.0f} TFLOP/s per GPU at {a.tok_s:,.0f} tok/s on {a.gpus} GPUs')
    print(f'  MFU vs datasheet BF16 {DATASHEET["bf16"]/1e12:.0f} TF: {100*per_gpu/DATASHEET["bf16"]:.1f}% | vs datasheet FP8 {DATASHEET["fp8"]/1e12:.0f} TF: {100*per_gpu/DATASHEET["fp8"]:.1f}%')
    if a.peak:
        p = json.load(open(a.peak)); pb, pf = p['bf16_16384_tflops'] * 1e12, p['fp8_16384_tflops'] * 1e12
        print(f'  MFU vs measured power-capped BF16 {pb/1e12:.0f} TF: {100*per_gpu/pb:.1f}% | vs measured FP8 {pf/1e12:.0f} TF: {100*per_gpu/pf:.1f}%')
    if a.trace:
        trace_report(a, f)


def bucket(n):
    l = n.lower()
    if 'nccl' in l: return 'NCCL (reduce/broadcast)'
    if 'flash' in l or 'fmha' in l or 'flashattn' in l: return 'attention core (FA4)'
    if '_gmm_fwd' in l: return 'expert FP8 GEMM (fwd + dgrad)'
    if 'deep_gemm' in l or 'k_grouped' in l or 'sm100_bf16' in l or 'sm100_' in l and 'gemm' in l and 'cutlass' not in l: return 'expert wgrad (DeepGEMM)'
    if 'grouped' in l and 'gemm' in l: return 'expert wgrad (grouped BF16)'
    if 'nvjet' in l or 'cublas' in l or ('cutlass' in l and 'gemm' in l) or 'gemm' in l: return 'dense GEMM (TE/cuBLAS)'
    if any(x in l for x in ('quantize', 'cast_transpose', 'mxfp8', 'dequant', 'amax', 'swizzle')): return 'TE quantize/cast'
    if any(x in l for x in ('gather_quant', 'swiglu', 'combine', 'gather2', '_gather_bf16', 'route', 'topk', 'sort', 'histc', 'cumsum', 'scatter')): return 'MoE routing/glue'
    if 'add_bf16_into_f32' in l or 'foreach' in l or 'multi_tensor' in l: return 'grad accum / foreach'
    if 'normuon' in l or 'newton' in l or 'muon' in l: return 'optimizer'
    if 'ce' in l and ('fwd' in l or 'bwd' in l or 'loss' in l): return 'LM head CE'
    if l.startswith('triton_'): return 'inductor fused (norm/residual/rope)'
    if l in ('_fwd', '_bwd') or 'qk' in l: return 'QK norm+RoPE (fused)'
    if 'elementwise' in l or 'reduce' in l or 'copy' in l or 'fill' in l: return 'aten elementwise/copy'
    return 'other'


def union(iv):
    iv.sort(); tot, cs, ce = 0.0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None: tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None: tot += ce - cs
    return tot


def trace_report(a, f):
    t = json.load(open(a.trace))
    k = [e for e in t['traceEvents'] if e.get('ph') == 'X' and e.get('cat') == 'kernel']
    st = min(e['ts'] for e in k); en = max(e['ts'] + e['dur'] for e in k); wall = en - st
    comp = [(e['ts'], e['ts'] + e['dur']) for e in k if 'nccl' not in e['name'].lower()]
    allk = [(e['ts'], e['ts'] + e['dur']) for e in k]
    busy_c, busy_a = union(comp), union(allk)
    nccl = [(e['ts'], e['ts'] + e['dur']) for e in k if 'nccl' in e['name'].lower()]
    nccl_exposed = busy_a - busy_c          # NCCL time with no compute kernel running
    steps = a.steps
    print(f'== trace rank 0: {steps} steps, wall {wall/1e6/steps:.3f} s/step')
    print(f'  GPU busy (any kernel) {100*busy_a/wall:.1f}% | compute kernels {100*busy_c/wall:.1f}% | idle {100*(wall-busy_a)/wall:.1f}% | NCCL not overlapped {100*nccl_exposed/wall:.1f}% (NCCL total {union(nccl)/1e6/steps:.3f} s/step)')
    cat = collections.Counter(); cnt = collections.Counter(); names = collections.Counter()
    for e in k:
        b = bucket(e['name']); cat[b] += e['dur']; cnt[b] += 1; names[(b, e['name'][:90])] += e['dur']
    tok = a.tokens_step / 2 if a.tokens_step else None     # tokens processed by this rank per step
    fl = {}
    if tok:
        fl['attention core (FA4)'] = f['attn_core'][1] * tok
        fl['expert FP8 GEMM (fwd + dgrad)'] = 2 * f['routed_experts'][0] * tok
        fl['expert wgrad (DeepGEMM)'] = f['routed_experts'][0] * tok
        fl['dense GEMM (TE/cuBLAS)'] = 3 * (f['attn_proj'][0] + f['dense_ffn'][0] + f['shared_expert'][0] + f['router'][0] + f['lm_head'][0]) * tok
    tot = sum(cat.values())
    print(f'  {"kernel class":38s} {"s/step":>7s} {"% of kernel time":>17s} {"kernels/step":>13s} {"TFLOP/s":>8s}')
    for b, d in cat.most_common():
        tf = f'{fl[b]/(d/steps/1e6)/1e12:8.0f}' if b in fl else ''
        print(f'  {b:38s} {d/steps/1e6:7.3f} {100*d/tot:16.1f}% {cnt[b]//steps:13d} {tf}')
    print('  -- largest kernels in "other" and glue classes')
    shown = collections.Counter()
    for (b, n), d in names.most_common():
        if b in ('other', 'aten elementwise/copy', 'TE quantize/cast', 'inductor fused (norm/residual/rope)', 'MoE routing/glue') and shown[b] < 4:
            print(f'     [{b}] {n:90s} {d/steps/1e3:7.1f} ms/step'); shown[b] += 1


if __name__ == '__main__':
    main()
