"""MXFP8 (e4m3 + e8m0 scale per 32 along K) through tl.dot_scaled with TMA on B300: speed and accuracy vs bf16."""
import torch, triton, time
import triton.language as tl
triton.set_allocator(lambda size, align, stream: torch.empty(size, device='cuda', dtype=torch.int8))


@triton.jit
def quant_kernel(X, Q, S, R, C, BR: tl.constexpr, BC: tl.constexpr):
    """Row-wise MX quantization: every 32 consecutive columns share one power-of-two scale (e8m0, bias 127)."""
    pr = tl.program_id(0); pc = tl.program_id(1)
    r = pr * BR + tl.arange(0, BR); c = pc * BC + tl.arange(0, BC)
    m = (r[:, None] < R) & (c[None, :] < C)
    x = tl.load(X + r[:, None] * C + c[None, :], mask=m, other=0.).to(tl.float32)
    xb = tl.reshape(x, (BR, BC // 32, 32))
    amax = tl.max(tl.abs(xb), axis=2)
    e = tl.ceil(tl.log2(tl.maximum(amax, 1e-30) / 448.0))          # smallest power of two with amax / 2^e <= 448
    e = tl.clamp(e, -127., 127.)
    q = xb / tl.exp2(e)[:, :, None]
    tl.store(Q + r[:, None] * C + c[None, :], tl.reshape(q, (BR, BC)).to(tl.float8e4nv), mask=m)
    sc = pc * (BC // 32) + tl.arange(0, BC // 32)
    tl.store(S + r[:, None] * (C // 32) + sc[None, :], (e + 127).to(tl.uint8), mask=(r[:, None] < R) & (sc[None, :] < C // 32))


def quant(x):
    R, C = x.shape; q = torch.empty(R, C, device='cuda', dtype=torch.float8_e4m3fn); s = torch.empty(R, C // 32, device='cuda', dtype=torch.uint8)
    quant_kernel[(triton.cdiv(R, 64), triton.cdiv(C, 128))](x, q, s, R, C, BR=64, BC=128); return q, s


@triton.jit
def mx_mm(a, sa, b, sb, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NUM_SMS: tl.constexpr):
    ad = tl.make_tensor_descriptor(a, shape=[M, K], strides=[K, 1], block_shape=[BM, BK])
    bd = tl.make_tensor_descriptor(b, shape=[N, K], strides=[K, 1], block_shape=[BN, BK])
    cd = tl.make_tensor_descriptor(c, shape=[M, N], strides=[N, 1], block_shape=[BM, BN])
    tm = tl.cdiv(M, BM); tn = tl.cdiv(N, BN); kt = tl.cdiv(K, BK)
    for t in tl.range(tl.program_id(0), tm * tn, NUM_SMS, flatten=True, warp_specialize=True):
        pm = t % tm; pn = t // tm
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN)
        for k in range(kt):
            x = ad.load([pm * BM, k * BK]); w = bd.load([pn * BN, k * BK])
            ks = k * (BK // 32) + tl.arange(0, BK // 32)
            xs = tl.load(sa + rm[:, None] * (K // 32) + ks[None, :]); ws = tl.load(sb + rn[:, None] * (K // 32) + ks[None, :])
            acc = tl.dot_scaled(x, xs, "e4m3", w.T, ws, "e4m3", acc)
        cd.store([pm * BM, pn * BN], acc.to(tl.bfloat16))


def run(aq, sa, bq, sb, BM, BN, BK, st, w):
    M, K = aq.shape; N = bq.shape[0]; c = torch.empty(M, N, device='cuda', dtype=torch.bfloat16)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    mx_mm[(min(sms, triton.cdiv(M, BM) * triton.cdiv(N, BN)),)](aq, sa, bq, sb, c, M, N, K, BM=BM, BN=BN, BK=BK, NUM_SMS=sms, num_stages=st, num_warps=w)
    return c


def bench(f, n=20):
    for _ in range(3): f()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n


M, N, K = 32768, 3072, 3072; fl = 2 * M * N * K
a = torch.randn(M, K, device='cuda', dtype=torch.bfloat16); b = torch.randn(N, K, device='cuda', dtype=torch.bfloat16) * .02
ref = a.float() @ b.float().T
tc = bench(lambda: a @ b.T); print(f'cuBLAS bf16 {tc*1e3:6.3f} ms {fl/tc/1e12:5.0f} TF', flush=True)
aq, sa = quant(a); bq, sb = quant(b); torch.cuda.synchronize()
tq = bench(lambda: quant(a)); print(f'quant activations {tq*1e3:6.3f} ms ({a.numel()*3/tq/1e12:.1f} TB/s)', flush=True)
for BM, BN, BK, st, w in ((128, 256, 128, 3, 8), (128, 256, 128, 2, 8), (128, 128, 128, 4, 8), (256, 128, 128, 3, 8), (128, 256, 256, 2, 8)):
    try:
        c = run(aq, sa, bq, sb, BM, BN, BK, st, w); torch.cuda.synchronize()
        err = ((c.float() - ref).norm() / ref.norm()).item(); tt = bench(lambda: run(aq, sa, bq, sb, BM, BN, BK, st, w))
        print(f'mxfp8 {BM}x{BN}x{BK} st={st} w={w}: {tt*1e3:6.3f} ms {fl/tt/1e12:5.0f} TF  {tc/tt:.2f}x cuBLAS bf16  relerr {err:.2e}', flush=True)
    except Exception as e: print(f'mxfp8 {BM}x{BN}x{BK} st={st} FAILED {type(e).__name__}: {str(e)[:200]}', flush=True)
