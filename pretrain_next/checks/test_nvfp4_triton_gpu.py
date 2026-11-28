#!/usr/bin/env python3
"""GPU tests of code/nvfp4_triton.py against the torch reference code/nvfp4_linear.py.
  1. RTN quantisation bit-identical to the reference (packed bytes and block scales): plain, 2D tiles, transposed read
  2. Hadamard path: same values up to rare fp32-summation ties (<0.1% of packed bytes differ)
  3. stochastic rounding unbiased where RTN is biased (block amax 6, values 0.7 -> RTN 0.5)
  4. GEMM on Triton-quantised operands == GEMM on reference-quantised operands
  5. NVFP4 linear forward + backward (all three GEMMs) speed vs BF16 F.linear at the flagship shapes, M = 32768
usage: CUDA_VISIBLE_DEVICES=0 OUT=... test_nvfp4_triton_gpu.py
"""
import json, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import nvfp4_linear as REF
import nvfp4_triton as T

torch.manual_seed(0); dev = 'cuda'; res = []


def check(n, ok, d=''):
    res.append((n, ok, d)); print(('PASS ' if ok else 'FAIL ') + n + (f'  [{d}]' if d else ''), flush=True)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def blocked_ref(s):
    return REF.to_blocked(s)


def same(qt, qr):
    pt, st, gt = qt; pr, sr_, gr = qr
    eq_p = torch.equal(pt.view(torch.uint8), pr.view(torch.uint8))
    eq_s = torch.equal(st.view(torch.uint8), blocked_ref(sr_).view(torch.uint8))
    return eq_p and eq_s and torch.equal(gt.reshape(()), gr.reshape(())), (pt.view(torch.uint8) != pr.view(torch.uint8)).float().mean().item()


x = torch.randn(4096, 3072, device=dev).bfloat16() * 2
w = (torch.randn(6144, 3072, device=dev) * 0.02).bfloat16()
ok1, d1 = same(T.quantize(x), REF.quantize(x))
ok2, d2 = same(T.quantize(w, two_d=True), REF.quantize(w, two_d=True))
ok3, d3 = same(T.quantize(w, two_d=True, trans=True), REF.quantize(w.t().contiguous(), two_d=True))
ok4, d4 = same(T.quantize(x, trans=True), REF.quantize(x.t().contiguous()))
check('1 RTN bit-identical to reference: plain / 2D / 2D transposed / transposed', ok1 and ok2 and ok3 and ok4,
      f'byte mismatch {d1:.1e} {d2:.1e} {d3:.1e} {d4:.1e}')
qh = T.quantize(x, rht=True, trans=True); rh = REF.quantize(x.t().contiguous(), rht=True)
_, d5 = same(qh, rh)
check('2 Hadamard path (fused fp32 dot in the column kernel) == reference up to rare summation ties', d5 < 1e-3, f'byte mismatch {d5:.1e}')
blk = torch.full((128, 16), 0.7, device=dev); blk[:, 0] = 6.0
blk = blk.repeat(1, 8)
m_sr = torch.stack([REF.dequantize(*REF.quantize(blk, sr=True)) for _ in range(32)]).mean(0)
m_rn = REF.dequantize(*REF.quantize(blk))
v_sr, v_rn = m_sr[:, 1:16].mean().item(), m_rn[:, 1:16].mean().item()
check('3 stochastic rounding unbiased (0.7 between grid 0.5 and 1.0; RTN gives 0.5)', abs(v_sr - 0.7) < 0.02 and abs(v_rn - 0.5) < 1e-6,
      f'SR mean {v_sr:.4f}, RTN {v_rn:.4f}')
a_ = torch.randn(2048, 3072, device=dev).bfloat16(); b_ = torch.randn(1024, 3072, device=dev).bfloat16()
ra, rb = REF.quantize(a_), REF.quantize(b_)
exact = REF.dequantize(*ra).double() @ REF.dequantize(*rb).double().t()
e_in = ((T.gemm(T.quantize(a_), T.quantize(b_)).double() - exact).norm() / exact.norm()).item()
e_post = ((REF.gemm(ra, rb).double() - exact).norm() / exact.norm()).item()
check('4 GEMM with both scale levels inside cuBLASLt == exact product of the dequantised operands (bf16 output rounding)',
      e_in < 3e-3 and e_in <= e_post, f'in-GEMM {e_in:.1e}, post-multiply {e_post:.1e}')


def bench(fn, it=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / it


# quantise-kernel config sweep on the largest operand (dY 32768 x 6144, transposed + SR: the slowest case)
big = torch.randn(32768, 6144, device=dev).bfloat16()
best = None
for br, bc, nw in ((16, 128, 4), (32, 128, 4), (32, 128, 8), (64, 128, 8), (32, 256, 8), (64, 64, 4), (16, 256, 4)):
    try:
        t_ = bench(lambda: T.quantize(big, sr=True, trans=True, BR=br, BC=bc, num_warps=nw), it=10)
        t2 = bench(lambda: T.quantize(big, BR=br, BC=bc, num_warps=nw), it=10)
        print(json.dumps(dict(BR=br, BC=bc, warps=nw, trans_sr_ms=round(t_ * 1e3, 3), plain_ms=round(t2 * 1e3, 3))), flush=True)
        if best is None or t_ + t2 < best[0]:
            best = (t_ + t2, dict(BR=br, BC=bc, num_warps=nw))
    except Exception as e:
        print('cfg', br, bc, nw, type(e).__name__, str(e)[:100])
T.CFG.update(best[1]); print('QUANT_CFG', best[1], flush=True)
bestc = None
for gr, bn, nw in ((1, 128, 4), (2, 128, 4), (4, 128, 4), (4, 256, 8), (8, 128, 8), (2, 256, 4), (4, 64, 4)):
    try:
        t_ = bench(lambda: T.quantize_cols(big, sr=True, rht=True, GROUPS=gr, BN=bn, num_warps=nw), it=10)
        gb = big.numel() * 2 * 2 / t_ / 1e12
        print(json.dumps(dict(GROUPS=gr, BN=bn, warps=nw, cols_sr_rht_ms=round(t_ * 1e3, 3), read_TBps=round(gb, 2))), flush=True)
        if bestc is None or t_ < bestc[0]:
            bestc = (t_, dict(GROUPS=gr, BN=bn, num_warps=nw))
    except Exception as e:
        print('cols cfg', gr, bn, nw, type(e).__name__, str(e)[:120])
T.COLS_CFG.update(bestc[1]); print('COLS_CFG', bestc[1], flush=True)

rows = []
for name, (n_, k_) in dict(attn_qg=(6144, 3072), attn_kv=(1024, 3072), attn_o=(3072, 3072), shared_w13=(6144, 3072), shared_w2=(3072, 3072)).items():
    xx = torch.randn(32768, k_, device=dev).bfloat16().requires_grad_(True)
    ww = (torch.randn(n_, k_, device=dev) * 0.02).bfloat16().requires_grad_(True)
    gg = torch.randn(32768, n_, device=dev).bfloat16()
    def step(f):
        def g():
            y_ = f(xx, ww); y_.backward(gg); xx.grad = ww.grad = None
        return g
    tb, tt = bench(step(F.linear)), bench(step(T.nvfp4_linear))
    r = dict(layer=name, N=n_, K=k_, bf16_ms=round(tb * 1e3, 3), nvfp4_ms=round(tt * 1e3, 3), speedup=round(tb / tt, 2))
    rows.append(r); print(json.dumps(r), flush=True)
# row quantisation v3 (elementwise, no in-register reshape): bit-identical to the reference, then speed
xb = torch.randn(32768, 6144, device=dev).bfloat16()
okv3 = all(same(T.quantize_rows_v3(t_), REF.quantize(t_))[0] for t_ in (xb[:4096].contiguous(), (torch.randn(4096, 3072, device=dev) * 3).bfloat16(), torch.randn(300, 1024, device=dev).bfloat16()))
check('6 row-quant v3 bit-identical to the reference (RTN, incl. ragged rows)', okv3)
for nw in (2, 4, 8):
    t_ = bench(lambda: T.quantize_rows_v3(xb, num_warps=nw), it=10); t2 = bench(lambda: T.quantize_rows_v3(xb, sr=True, num_warps=nw), it=10)
    print(json.dumps(dict(v3_warps=nw, rtn_ms=round(t_ * 1e3, 3), sr_ms=round(t2 * 1e3, 3), rtn_TBps=round(xb.numel() * 2.5 / t_ / 1e12, 2))), flush=True)
b16 = blk.bfloat16().contiguous()
def deq_const(q):
    P_, S_, g_ = q
    return REF.dequantize(P_, torch.full((P_.shape[0], P_.shape[1] * 2 // 16), float(S_.float()[0]), device=dev).to(torch.float8_e4m3fn), g_)
v3_sr = torch.stack([deq_const(T.quantize_rows_v3(b16, sr=True)) for _ in range(32)]).mean(0)[:, 1:16].mean().item()
v3_rn = deq_const(T.quantize_rows_v3(b16))[:, 1:16].mean().item()
check('7 row-quant v3 stochastic rounding unbiased (0.7 -> SR mean 0.7, RTN 0.5)', abs(v3_sr - 0.7) < 0.02 and abs(v3_rn - 0.5) < 1e-6, f'SR {v3_sr:.4f}, RTN {v3_rn:.4f}')
# production variant: NVFP4 fwd + dgrad, BF16 wgrad (weights cached)
rows_fd = []
for name, (n_, k_) in dict(attn_qg=(6144, 3072), attn_kv=(1024, 3072), attn_o=(3072, 3072), shared_w13=(6144, 3072), shared_w2=(3072, 3072)).items():
    xx = torch.randn(32768, k_, device=dev).bfloat16().requires_grad_(True)
    ww = (torch.randn(n_, k_, device=dev) * 0.02).bfloat16().requires_grad_(True)
    gg = torch.randn(32768, n_, device=dev).bfloat16()
    def stepfd(f):
        def g():
            y_ = f(xx, ww); y_.backward(gg); xx.grad = ww.grad = None
        return g
    tb, tt = bench(stepfd(F.linear)), bench(stepfd(T.nvfp4_linear_fd))
    r = dict(layer=name, variant='fwd+dgrad NVFP4, wgrad BF16', bf16_ms=round(tb * 1e3, 3), nvfp4_ms=round(tt * 1e3, 3), speedup=round(tb / tt, 2))
    rows_fd.append(r); print(json.dumps(r), flush=True)
x = (torch.randn(8192, 3072, device=dev) * 0.5).bfloat16().requires_grad_(True)
w = (torch.randn(6144, 3072, device=dev) * 0.02).bfloat16().requires_grad_(True)
dy = torch.randn(8192, 6144, device=dev).bfloat16()
y_ref = F.linear(x, w); y_ref.backward(dy); dx_ref, dw_ref = x.grad.clone(), w.grad.clone(); x.grad = w.grad = None
y2 = T.nvfp4_linear_fd(x, w); y2.backward(dy)
check('5b production variant: wgrad bit-identical to BF16, fwd / dgrad at FP4 error', torch.equal(w.grad, dw_ref) and rel(y2, y_ref) < 0.2 and rel(x.grad, dx_ref) < 0.2,
      f'fwd {rel(y2, y_ref):.3f}, dgrad {rel(x.grad, dx_ref):.3f}, wgrad equal {torch.equal(w.grad, dw_ref)}')
check('5c production variant faster than BF16 on the large shapes', min(r['speedup'] for r in rows_fd if r['layer'] != 'attn_kv') > 1.0,
      f"speedups {[r['speedup'] for r in rows_fd]}")
rows += rows_fd
check('5 full NVFP4 recipe (FP4 wgrad) fwd+bwd faster than BF16 on the large shapes (qg, o, shared)',
      min(r['speedup'] for r in rows if r['layer'] != 'attn_kv') > 1.0, f"speedups {[r['speedup'] for r in rows]}")
json.dump(dict(results=[dict(name=n, ok=o, detail=d) for n, o, d in res], speed=rows), open(os.environ.get('OUT', '/tmp/nvfp4_triton.json'), 'w'), indent=1)
bad = [r for r in res if not r[1]]
print(f'NVFP4_TRITON {"OK" if not bad else "FAIL"}: {len(res) - len(bad)}/{len(res)}')
