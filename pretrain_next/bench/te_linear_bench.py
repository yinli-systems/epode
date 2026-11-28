#!/usr/bin/env python3
"""Transformer Engine linear forward+backward at the flagship dense shapes (M tokens per micro-batch), run in /opt/te-venv
(source pretrain_next/deps/te_env.sh first). Weights are quantised once and reused (is_first_microbatch=False after the
first call), as with gradient accumulation in training.
Variants: torch BF16 F.linear | TE BF16 | FP8 DelayedScaling / CurrentScaling (HYBRID: E4M3 fwd, E5M2 bwd) | TE NVFP4 (full recipe: RHT + SR + 2D weights, FP4 wgrad) |
          TE NVFP4 / MXFP8 with backward_override='high_precision' (low precision forward only, BF16 backward) | TE MXFP8.
usage: te_linear_bench.py OUT.json [--tokens 32768]
"""
import argparse, json, time
import torch
import torch.nn.functional as F
import transformer_engine.pytorch as te
from transformer_engine.common import recipe as R

SHAPES = dict(attn_qg=(6144, 3072), attn_kv=(1024, 3072), attn_qgkv_merged=(7168, 3072), attn_o=(3072, 3072),
              shared_w13=(6144, 3072), shared_w2=(3072, 3072), dense_w13=(18432, 3072), dense_w2=(3072, 9216))


def bench(fn, it=20):
    for _ in range(5): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / it


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--tokens', type=int, default=32768); a = ap.parse_args()
    M, rows = a.tokens, []
    variants = {
        'te_bf16': None,
        'nvfp4_full': R.NVFP4BlockScaling(),
        'nvfp4_fwd_only': R.NVFP4BlockScaling(backward_override='high_precision'),
        'mxfp8': R.MXFP8BlockScaling(),
        'mxfp8_fwd_only': R.MXFP8BlockScaling(backward_override='high_precision'),
        'fp8_delayed': R.DelayedScaling(fp8_format=R.Format.HYBRID, amax_history_len=16, amax_compute_algo='max'),
        'fp8_current': R.Float8CurrentScaling(fp8_format=R.Format.HYBRID),
        'fp8_current_fwd_only': R.Float8CurrentScaling(fp8_format=R.Format.HYBRID, backward_override='high_precision'),
    }
    for name, (N, K) in SHAPES.items():
        x = torch.randn(M, K, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn(M, N, device='cuda', dtype=torch.bfloat16)
        w = (torch.randn(N, K, device='cuda') * 0.02).bfloat16().requires_grad_(True)
        def ref():
            y = F.linear(x, w); y.backward(g); x.grad = w.grad = None
        r = dict(layer=name, M=M, N=N, K=K, torch_bf16_ms=round(bench(ref) * 1e3, 3))
        for vn, rec in variants.items():
            lin = te.Linear(K, N, bias=False, params_dtype=torch.bfloat16).cuda()
            state = {'first': True}
            def step():
                if rec is None:
                    y = lin(x)
                else:
                    with te.autocast(enabled=True, recipe=rec):
                        y = lin(x, is_first_microbatch=state['first'])
                state['first'] = False
                y.backward(g); x.grad = None; lin.weight.grad = None
            try:
                r[vn + '_ms'] = round(bench(step) * 1e3, 3)
            except Exception as e:
                r[vn + '_ms'] = f'{type(e).__name__}: {str(e)[:80]}'
            del lin
        base = r['torch_bf16_ms']
        r['speedups'] = {k[:-3]: round(base / v, 2) for k, v in r.items() if k.endswith('_ms') and isinstance(v, float) and k != 'torch_bf16_ms'}
        rows.append(r); print(json.dumps(r), flush=True)
        torch.cuda.empty_cache()
    json.dump(rows, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
