#!/usr/bin/env python3
"""GPU tests of code/nvfp4_linear.py on B300.
  1. quantize -> dequantize relative error (activations ~ e2m1 resolution); 2D weight scales constant per 16x16 tile
  2. layout: torch._scaled_mm on the packed operands == matmul of the dequantised operands (packing order + scale swizzle)
  3. NVFP4 linear forward / dgrad / wgrad vs BF16: relative L2 error; stochastic rounding unbiased (mean of 64 draws)
  4. speed: forward + backward per flagship shape (M = 32768), eager and torch.compile, vs BF16 F.linear
usage: CUDA_VISIBLE_DEVICES=0 test_nvfp4_gpu.py [--tokens 32768]
"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import nvfp4_linear as N

torch.manual_seed(0); dev = 'cuda'
res = []


def check(name, ok, d=''):
    res.append((name, ok, d)); print(('PASS ' if ok else 'FAIL ') + name + (f'  [{d}]' if d else ''), flush=True)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


ap = argparse.ArgumentParser(); ap.add_argument('--tokens', type=int, default=32768); a = ap.parse_args()

# 1. quantize / dequantize
x = torch.randn(4096, 3072, device=dev) * torch.rand(4096, 1, device=dev) * 3
q = N.quantize(x); e1 = rel(N.dequantize(*q), x)
w = torch.randn(3072, 3072, device=dev) * 0.02
qw = N.quantize(w, two_d=True); e2 = rel(N.dequantize(*qw), w)
s = qw[1].float().view(192, 16, 192)
tile_const = bool((s == s[:, :1, :]).all())
check('1 quantize/dequantize error at FP4 resolution, 2D tiles share one scale', e1 < 0.12 and e2 < 0.12 and tile_const,
      f'act rel {e1:.3f}, weight 2D rel {e2:.3f}, tile scales constant {tile_const}')

# 2. layout: scaled_mm == dequantised matmul
A = torch.randn(1024, 3072, device=dev); B = torch.randn(2048, 3072, device=dev)
qa, qb = N.quantize(A), N.quantize(B)
ref = N.dequantize(*qa) @ N.dequantize(*qb).t()
got = N.gemm(qa, qb).float()
e = rel(got, ref)
check('2 cuBLAS FP4 GEMM == matmul of dequantised operands (packing + swizzle)', e < 5e-3, f'rel {e:.2e}')

# 3. linear vs bf16
M, K, Nn = 8192, 3072, 6144
x = (torch.randn(M, K, device=dev) * 0.5).bfloat16().requires_grad_(True)
w = (torch.randn(Nn, K, device=dev) * 0.02).bfloat16().requires_grad_(True)
dy = torch.randn(M, Nn, device=dev).bfloat16()
y_ref = F.linear(x, w); y_ref.backward(dy); dx_ref, dw_ref = x.grad.clone(), w.grad.clone(); x.grad = w.grad = None
y = N.nvfp4_linear(x, w); y.backward(dy)
ey, edx, edw = rel(y, y_ref), rel(x.grad, dx_ref), rel(w.grad, dw_ref)
check('3a NVFP4 linear fwd / dgrad / wgrad error vs BF16 (FP4-level, finite)', max(ey, edx, edw) < 0.2 and all(torch.isfinite(t).all() for t in (y, x.grad, w.grad)),
      f'fwd {ey:.3f}, dgrad {edx:.3f}, wgrad {edw:.3f}')
xs = torch.full((256, 64), 0.3, device=dev)              # 0.3 lies between grid points: RTN is biased, SR must not be
m_sr = torch.stack([N.dequantize(*N.quantize(xs, sr=True)) for _ in range(64)]).mean(0).mean().item()
m_rn = N.dequantize(*N.quantize(xs)).mean().item()
check('3b stochastic rounding unbiased (mean of 64 draws ~ 0.3; RTN biased)', abs(m_sr - 0.3) < 0.01, f'SR mean {m_sr:.4f}, RTN {m_rn:.4f}')

# 4. speed
def bench(fn, it=10):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / it


rows = []
comp = torch.compile(N.nvfp4_linear)
for name, (n_, k_) in dict(attn_qg=(6144, 3072), attn_o=(3072, 3072), shared_w13=(6144, 3072), shared_w2=(3072, 3072)).items():
    xx = torch.randn(a.tokens, k_, device=dev).bfloat16().requires_grad_(True)
    ww = (torch.randn(n_, k_, device=dev) * 0.02).bfloat16().requires_grad_(True)
    gg = torch.randn(a.tokens, n_, device=dev).bfloat16()
    def step(f):
        def g():
            y_ = f(xx, ww); y_.backward(gg); xx.grad = ww.grad = None
        return g
    t_bf = bench(step(F.linear)); t_e = bench(step(N.nvfp4_linear)); t_c = bench(step(comp))
    r = dict(layer=name, M=a.tokens, N=n_, K=k_, bf16_ms=round(t_bf * 1e3, 2), nvfp4_eager_ms=round(t_e * 1e3, 2), nvfp4_compiled_ms=round(t_c * 1e3, 2),
             speedup_compiled=round(t_bf / t_c, 2))
    rows.append(r); print(json.dumps(r), flush=True)
best = min(r['speedup_compiled'] for r in rows)
check('4 compiled NVFP4 fwd+bwd faster than BF16 on every shape', best > 1.0, f'min speedup {best}')
json.dump(dict(results=[dict(name=n, ok=o, detail=d) for n, o, d in res], speed=rows), open(os.environ.get('OUT', '/tmp/nvfp4_test.json'), 'w'), indent=1)
bad = [r for r in res if not r[1]]
print(f'NVFP4_GPU {"OK" if not bad else "FAIL"}: {len(res) - len(bad)}/{len(res)}')
