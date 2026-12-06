#!/usr/bin/env python3
"""BF16 vs FP8 GEMM speed at the 1B model's real training shapes (one micro-batch of 32 x 4096 tokens).

Times forward (x W^T), input-grad (g W) and weight-grad (g^T x) GEMMs for each projection, BF16 against
torch._scaled_mm with row-wise scales (FP8 e4m3, cuBLAS), including the cast/scale kernels FP8 needs.
usage: fp8_gemm_bench14.py
"""
import torch

M = 32 * 4096
SHAPES = dict(wqg=(2560, 1280), wkv=(512, 1280), wo=(1280, 1280), shared_w13=(2560, 1280), shared_w2=(1280, 1280), head=(49152, 1280))
E4 = torch.float8_e4m3fn


def timeit(fn, n=20):
    for _ in range(3):
        fn()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    torch.cuda.synchronize(); s.record()
    for _ in range(n):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / n


def q_rows(t):
    amax = t.abs().amax(-1, keepdim=True).float().clamp(min=1e-12)
    scale = 448.0 / amax
    return (t.float() * scale).to(E4), (1 / scale)


def fp8_mm(a, b_t):
    """a (m,k) bf16, b_t (n,k) bf16 -> a @ b_t^T, quantizing both row-wise along k."""
    qa, sa = q_rows(a); qb, sb = q_rows(b_t)
    return torch._scaled_mm(qa, qb.t(), sa, sb.t(), out_dtype=torch.bfloat16)


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__)
    tot_b = tot_f = 0.
    for name, (n, k) in SHAPES.items():
        x = torch.randn(M, k, device='cuda', dtype=torch.bfloat16)
        w = torch.randn(n, k, device='cuda', dtype=torch.bfloat16) * .02
        g = torch.randn(M, n, device='cuda', dtype=torch.bfloat16)
        flops = 2 * M * n * k
        rb = [timeit(lambda: x @ w.t()), timeit(lambda: g @ w), timeit(lambda: g.t() @ x)]
        try:
            fq = torch.compile(fp8_mm)
            rf = [timeit(lambda: fq(x, w)), timeit(lambda: fq(g, w.t().contiguous())), timeit(lambda: fq(g.t().contiguous(), x.t().contiguous()))]
            err = ((fq(x, w).float() - (x @ w.t()).float()).norm() / (x @ w.t()).float().norm()).item()
        except Exception as ex:
            rf, err = [float('nan')] * 3, repr(ex)[:120]
        tot_b += sum(rb); tot_f += sum(rf)
        print(f'{name:11s} n{n:6d} k{k:5d}  bf16 fwd/dx/dw ms {rb[0]:.3f}/{rb[1]:.3f}/{rb[2]:.3f} '
              f'({flops * 3 / sum(rb) / 1e9:.0f} TFLOPS)  fp8 {rf[0]:.3f}/{rf[1]:.3f}/{rf[2]:.3f} '
              f'({flops * 3 / sum(rf) / 1e9:.0f} TFLOPS incl. casts)  rel err {err}', flush=True)
    print(f'TOTAL one micro, one layer each: bf16 {tot_b:.2f} ms  fp8 {tot_f:.2f} ms  speedup {tot_b / tot_f:.2f}x')


if __name__ == '__main__':
    main()
