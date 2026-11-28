#!/usr/bin/env python3
"""Per-shape GEMM throughput of the flagship (shape A, d3072) on one B300: BF16 (cuBLAS mm) vs FP8 row-scaled vs NVFP4
(torch._scaled_mm, e2m1 x2 with e4m3 scales per 16 elements). Each linear layer is timed in its three training
orientations (forward Y = X W^T, dgrad dX = dY W, wgrad dW = dY^T X) at M tokens per micro-batch.
GEMM time only: quantisation cost is NOT included here (measured separately when the kernels exist).
usage: gemm_shapes_bench.py [--tokens 32768] [--iters 30] OUT.json
"""
import argparse, json, torch

D, HD, NH, NKV, DFF, SFF, EFF, V = 3072, 128, 24, 4, 9216, 3072, 1408, 65536
LAYERS = {   # name: (out N, in K, count per step-layer stack)
    'attn_qg': (2 * NH * HD, D, 26), 'attn_kv': (2 * NKV * HD, D, 26), 'attn_o': (D, NH * HD, 26),
    'shared_w13': (2 * SFF, D, 24), 'shared_w2': (D, SFF, 24),
    'dense_w13': (2 * DFF, D, 2), 'dense_w2': (D, DFF, 2),
    'router': (44, D, 24), 'head_chunk': (V, D, 1),
}


def timeit(fn, iters):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters / 1e3


def gemm_fns(M, N, K):
    dev = 'cuda'
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16); b = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
    out = {'bf16': lambda: a @ b.t()}
    a8, b8 = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
    sa = torch.ones(M, 1, device=dev); sb = torch.ones(1, N, device=dev)
    out['fp8_row'] = lambda: torch._scaled_mm(a8, b8.t(), sa, sb, out_dtype=torch.bfloat16)
    if K % 32 == 0 and N % 16 == 0 and M % 128 == 0:
        a4 = torch.randint(0, 255, (M, K // 2), dtype=torch.uint8, device=dev).view(torch.float4_e2m1fn_x2)
        b4 = torch.randint(0, 255, (N, K // 2), dtype=torch.uint8, device=dev).view(torch.float4_e2m1fn_x2)
        s4a = torch.ones(M * K // 16, device=dev).to(torch.float8_e4m3fn); s4b = torch.ones(N * K // 16, device=dev).to(torch.float8_e4m3fn)
        out['nvfp4'] = lambda: torch._scaled_mm(a4, b4.t(), s4a, s4b, out_dtype=torch.bfloat16)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--tokens', type=int, default=32768); ap.add_argument('--iters', type=int, default=30)
    a = ap.parse_args(); M = a.tokens; rows = []
    for name, (N, K, cnt) in LAYERS.items():
        m_ = 16384 if name == 'head_chunk' else M
        for orient, (mm, nn_, kk) in {'fwd': (m_, N, K), 'dgrad': (m_, K, N), 'wgrad': (N, K, m_)}.items():
            r = dict(layer=name, orient=orient, M=mm, N=nn_, K=kk, count=cnt)
            for prec, fn in gemm_fns(mm, nn_, kk).items():
                try:
                    t = timeit(fn, a.iters); r[prec + '_ms'] = round(t * 1e3, 4); r[prec + '_tflops'] = round(2 * mm * nn_ * kk / t / 1e12, 1)
                except Exception as e:
                    r[prec + '_err'] = f'{type(e).__name__}: {str(e)[:120]}'
            rows.append(r); print(json.dumps(r), flush=True)
            torch.cuda.empty_cache()
    json.dump(rows, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
