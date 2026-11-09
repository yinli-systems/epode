"""Can Triton (TMA descriptors, persistent, warp-specialized) match cuBLAS on B300 (sm103), in bf16 and in FP8?"""
import torch, triton, time, sys
import triton.language as tl
triton.set_allocator(lambda size, align, stream: torch.empty(size, device='cuda', dtype=torch.int8))


@triton.jit
def mm_kernel(a, b, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NUM_SMS: tl.constexpr, WS: tl.constexpr):
    ad = tl.make_tensor_descriptor(a, shape=[M, K], strides=[K, 1], block_shape=[BM, BK])
    bd = tl.make_tensor_descriptor(b, shape=[N, K], strides=[K, 1], block_shape=[BN, BK])
    cd = tl.make_tensor_descriptor(c, shape=[M, N], strides=[N, 1], block_shape=[BM, BN])
    tiles_m = tl.cdiv(M, BM); tiles_n = tl.cdiv(N, BN); kt = tl.cdiv(K, BK)
    for t in tl.range(tl.program_id(0), tiles_m * tiles_n, NUM_SMS, flatten=True, warp_specialize=WS):
        GROUP = 8
        g = t // (GROUP * tiles_n); fm = g * GROUP; gs = min(tiles_m - fm, GROUP)
        pm = fm + (t % gs); pn = (t % (GROUP * tiles_n)) // gs
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(kt):
            x = ad.load([pm * BM, k * BK]); w = bd.load([pn * BN, k * BK])
            acc = tl.dot(x, w.T, acc)
        cd.store([pm * BM, pn * BN], acc.to(tl.bfloat16))


def run(a, b, BM, BN, BK, ws, stages, warps):
    M, K = a.shape; N = b.shape[0]; c = torch.empty(M, N, device='cuda', dtype=torch.bfloat16)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    grid = (min(sms, triton.cdiv(M, BM) * triton.cdiv(N, BN)),)
    mm_kernel[grid](a, b, c, M, N, K, BM=BM, BN=BN, BK=BK, NUM_SMS=sms, WS=ws, num_stages=stages, num_warps=warps)
    return c


def bench(f, n=20):
    for _ in range(3): f()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n


M, N, K = 32768, 3072, 3072; fl = 2 * M * N * K
a = torch.randn(M, K, device='cuda', dtype=torch.bfloat16); b = torch.randn(N, K, device='cuda', dtype=torch.bfloat16) * .02
print('triton', triton.__version__, 'torch', torch.__version__, flush=True)
tc = bench(lambda: a @ b.T); print(f'cuBLAS bf16        {tc*1e3:6.3f} ms {fl/tc/1e12:6.0f} TF', flush=True)
a8, b8 = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn); one = torch.ones((), device='cuda')
try:
    t8 = bench(lambda: torch._scaled_mm(a8, b8.T, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)); print(f'cuBLAS fp8 tensor  {t8*1e3:6.3f} ms {fl/t8/1e12:6.0f} TF', flush=True)
except Exception as e: print('cuBLAS fp8 failed', str(e)[:120])
ref = (a.float() @ b.float().T)
for dt, A, B in (('bf16', a, b), ('fp8', a8, b8)):
    best = None
    for BM, BN, BK, ws, st, w in ((128, 256, 64, True, 3, 8), (128, 256, 64, False, 3, 8), (128, 128, 64, True, 4, 4), (128, 256, 128, True, 3, 8),
                                  (256, 128, 64, True, 3, 8), (128, 256, 128, False, 3, 8)):
        try:
            c = run(A, B, BM, BN, BK, ws, st, w); torch.cuda.synchronize()
            err = ((c.float() - ref).norm() / ref.norm()).item()
            tt = bench(lambda: run(A, B, BM, BN, BK, ws, st, w))
            print(f'triton {dt:4s} {BM}x{BN}x{BK} ws={ws:d} st={st} w={w}: {tt*1e3:6.3f} ms {fl/tt/1e12:6.0f} TF relerr {err:.1e}', flush=True)
        except Exception as e: print(f'triton {dt} {BM}x{BN}x{BK} ws={ws} FAILED {type(e).__name__}: {str(e)[:150]}', flush=True)
