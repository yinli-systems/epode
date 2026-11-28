#!/usr/bin/env python3
"""Expert weight gradient at the flagship shapes (E=44, d=3072, F=1408, micro 8 -> ~131k token-expert rows, each expert
padded to a multiple of 128 as moe_fp8 does): current path (torch._grouped_mm in BF16 + fp32 add into the master grad)
vs DeepGEMM k_grouped_bf16_gemm_tn_contiguous accumulating straight into the fp32 master grad (no precision change:
BF16 inputs, fp32 accumulation; it skips the bf16 rounding of dW). Run in te-venv with deps/dg_env.sh.
usage: deepgemm_wgrad_bench.py [--psum]
"""
import argparse, time
import torch
import deep_gemm as dg

E, D, F = 44, 3072, 1408
ap = argparse.ArgumentParser(); ap.add_argument('--psum', action='store_true'); a = ap.parse_args()
torch.manual_seed(0)
g = torch.Generator().manual_seed(1)
counts = torch.distributions.Dirichlet(torch.full((E,), 8.0)).sample() * 131072
rows = [max(128, int((c.item() + 127) // 128 * 128)) for c in counts]       # padded per expert, as moe_fp8
M = sum(rows)
offs = torch.tensor(rows, device='cuda').cumsum(0).to(torch.int32)


def bench(fn, it=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / it


for name, N, K in (('w13 (E, 2F, d)', 2 * F, D), ('w2 (E, d, F)', D, F)):
    A = (torch.randn(M, N, device='cuda') * 0.01).bfloat16()        # grad of the GEMM output (rows, N)
    B = torch.randn(M, K, device='cuda').bfloat16()                  # GEMM input (rows, K)
    master = torch.zeros(E, N, K, device='cuda', dtype=torch.float32)
    def base():
        dw = torch._grouped_mm(A.t(), B, offs=offs)                  # (E, N, K) bf16
        master.add_(dw)
    def dgk():
        dg.k_grouped_bf16_gemm_tn_contiguous(A, B, master, rows, torch.tensor(rows, device='cuda', dtype=torch.int32), master)
    lay = torch.tensor(rows, device='cuda', dtype=torch.int32)
    def dgk2():                                                      # layout tensor prebuilt (as in training)
        dg.k_grouped_bf16_gemm_tn_contiguous(A, B, master, rows, lay, master)
    def dgk3():                                                      # psum layout: cumulative ends on the GPU, no host list
        dg.k_grouped_bf16_gemm_tn_contiguous(A, B, master, None, offs, master, use_psum_layout=True)
    fl = 2 * M * N * K
    tb, td, tp = bench(base), bench(dgk2), bench(dgk3)
    m3 = torch.zeros_like(master); dg.k_grouped_bf16_gemm_tn_contiguous(A, B, m3, None, offs, m3, use_psum_layout=True)
    # exactness vs fp64 reference on a fresh accumulator
    ref = torch.zeros(E, N, K, device='cuda', dtype=torch.float64); s = 0
    for e, r in enumerate(rows):
        ref[e] = A[s:s + r].double().t() @ B[s:s + r].double(); s += r
    m1 = torch.zeros_like(master); dw = torch._grouped_mm(A.t(), B, offs=offs); m1.add_(dw)
    m2 = torch.zeros_like(master); dg.k_grouped_bf16_gemm_tn_contiguous(A, B, m2, rows, lay, m2)
    e1 = ((m1.double() - ref).norm() / ref.norm()).item(); e2 = ((m2.double() - ref).norm() / ref.norm()).item()
    print(f'{name:16s} rows {M}  current (grouped_mm + fp32 add) {tb*1e3:6.3f} ms [{fl/tb/1e12:5.0f} TF] | '
          f'DeepGEMM K-grouped fp32-accumulate {td*1e3:6.3f} ms [{fl/td/1e12:5.0f} TF]  speedup {tb/td:.2f}x | '
          f'rel err vs fp64: current {e1:.1e}, DeepGEMM {e2:.1e}', flush=True)
    e3 = ((m3.double() - ref).norm() / ref.norm()).item()
    print(f'{"":16s} psum layout (offs on GPU, no host sync) {tp*1e3:6.3f} ms [{fl/tp/1e12:5.0f} TF] speedup {tb/tp:.2f}x | rel err {e3:.1e}', flush=True)
