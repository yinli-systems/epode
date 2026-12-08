#!/usr/bin/env python3
"""Exact size, memory, FLOP and time plan for a Keyframe MoE config (the 7B: kf7b_cfg.json), plus the shape grid that
bench_moe7b.py measures. Pure arithmetic, no torch needed; the counting matches kf12_model.parameter_report.

Choices behind kf7b_cfg.json (from measured runs):
  * E06 (64 experts x ff 384, top-8) reaches only ~30% MFU on a B300 at 123.5K tok/s: each expert GEMM is tiny, and
    routing / gather / scatter dominate. The 7B uses fewer, wider experts (44 x ff 1024, top-4).
  * Two B300 pods have no fast link, so training is DiLoCo with the whole model on each GPU: total size must fit one
    268 GiB GPU with optimizer state and activations. ~7B total is the ceiling without sharding.
  * Tied 49K embedding (Model12): the ~260B tokens already tokenized are reused as they are.
usage: plan7b.py [--cfg kf7b_cfg.json] [--micro 8] [--tokens 100e9] [--mfu 0.40] [--peak 2.25e15] [--grid]
"""
import argparse, json, os

HERE = os.path.dirname(os.path.abspath(__file__))


def report(c):
    attention = c['d'] * 2 * c['n_head'] * c['head_dim'] + c['d'] * 2 * c['n_kv'] * c['head_dim'] + c['n_head'] * c['head_dim'] * c['d']
    expert, shared, dense = 3 * c['d'] * c['exp_ff'], 3 * c['d'] * c['shared_ff'], 3 * c['d'] * c['dense_ff']
    n_moe = c['n_layer'] - c['n_dense']
    emb = c['vocab'] * c['d']
    trunk = c['n_layer'] * attention + n_moe * (c['n_exp'] * expert + shared) + c['n_dense'] * dense
    active = c['n_layer'] * attention + n_moe * (c['top_k'] * expert + shared) + c['n_dense'] * dense
    return dict(embedding=emb, trunk=trunk, total=emb + trunk, active_trunk=active, active_with_head=active + emb,
                expert_params_share=n_moe * c['n_exp'] * expert / (emb + trunk))


def attn_flops_per_token(c):
    """Forward+backward attention score/value FLOPs per token (QK^T and AV), causal, sliding window on local layers."""
    seq, w = c['seq'], c['window']
    n_global = c['n_layer'] // c['global_every']
    n_local = c['n_layer'] - n_global
    ctx_local = w / 2 if w < seq else seq / 2          # mean causal context length
    ctx_global = seq / 2
    per_layer = lambda ctx: 2 * 2 * c['n_head'] * c['head_dim'] * ctx      # QK and AV, 2 FLOP per MAC
    return 3 * (n_local * per_layer(ctx_local) + n_global * per_layer(ctx_global))      # x3: fwd + bwd


def memory_gib(c, r, micro):
    """Rough peak, calibrated on E06 (3.3B, d1536, 24 layers): 106 GiB at micro 8, 74 GiB at micro 4."""
    state = r['total'] * 16 / 2**30                      # fp32 master + bf16 shadow + grads + optimizer moments
    e06_state = 3.3e9 * 16 / 2**30
    e06_act_per_micro = (106.1 - 73.9) / 4               # GiB per micro row at d1536 / 24 layers / top-8 x ff384
    scale = (c['d'] / 1536) * (c['n_layer'] / 24) * ((c['top_k'] * c['exp_ff'] + c['shared_ff']) / (8 * 384 + 1536)) ** .5
    fixed = max(8.0, 73.9 - e06_state - 4 * e06_act_per_micro)     # compile workspace, CE chunks, allocator slack (>= 8 GiB)
    return dict(state=round(state, 1), activations=round(micro * e06_act_per_micro * scale, 1), fixed=round(fixed, 1),
                total=round(state + micro * e06_act_per_micro * scale + fixed, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default=os.path.join(HERE, 'kf7b_cfg.json')); ap.add_argument('--micro', type=int, default=8)
    ap.add_argument('--tokens', type=float, default=100e9); ap.add_argument('--mfu', type=float, default=0.40)
    ap.add_argument('--peak', type=float, default=2.25e15, help='dense BF16 FLOP/s of one GPU')
    ap.add_argument('--gpus', type=int, default=2); ap.add_argument('--grid', action='store_true')
    a = ap.parse_args()
    c = json.load(open(a.cfg)); r = report(c)
    fpt = 6 * r['active_with_head'] + attn_flops_per_token(c)
    tps = a.mfu * a.peak / fpt
    days = a.tokens / (tps * a.gpus) / 86400
    rows = c['seq'] * a.micro
    print(f"config {os.path.basename(a.cfg)}: d={c['d']} L={c['n_layer']} experts={c['n_exp']}x ff{c['exp_ff']} top-{c['top_k']} shared ff{c['shared_ff']}")
    print(f"  total {r['total']/1e9:.2f}B  (embedding {r['embedding']/1e9:.2f}B, experts {100*r['expert_params_share']:.0f}% of params)")
    print(f"  active {r['active_trunk']/1e9:.2f}B trunk, {r['active_with_head']/1e9:.2f}B with head")
    print(f"  tokens per expert per micro-batch: {rows * c['top_k'] / c['n_exp']:.0f}  (E06: {8*4096*8/64:.0f} at micro 8)")
    print(f"  expert GEMM shapes: [{rows * c['top_k'] // c['n_exp']} x {c['d']}] @ [{c['d']} x {2*c['exp_ff']}] and [.. x {c['exp_ff']}] @ [{c['exp_ff']} x {c['d']}]")
    print(f"  FLOP/token {fpt/1e9:.2f} G; at MFU {a.mfu:.0%} of {a.peak/1e15:.2f} PFLOP/s: {tps/1e3:.0f}K tok/s per GPU, "
          f"{tps*a.gpus*86400/1e9:.1f}B tokens/day on {a.gpus} GPUs; {a.tokens/1e9:.0f}B tokens in {days:.1f} days")
    print(f"  memory at micro {a.micro} (estimate, calibrated on E06): {memory_gib(c, r, a.micro)} GiB of 268")
    if a.grid:
        print('\nshape grid for bench_moe7b.py (same d / layers / attention, total kept near 7B):')
        for n_exp, ff, k in ((32, 1408, 4), (44, 1024, 4), (64, 704, 6), (88, 512, 8), (24, 1856, 2)):
            g = dict(c, n_exp=n_exp, exp_ff=ff, top_k=k); gr = report(g)
            print(f"  experts {n_exp:3d} x ff {ff:4d} top-{k}: total {gr['total']/1e9:.2f}B active {gr['active_with_head']/1e9:.2f}B "
                  f"tokens/expert/micro {rows*k/n_exp:.0f}")


if __name__ == '__main__':
    main()
