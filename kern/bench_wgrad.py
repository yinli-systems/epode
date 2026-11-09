import torch, time
from wgrad_acc import wgrad_acc_
torch.manual_seed(0)
def bench(f, n=20):
    for _ in range(3): f()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n
for name, E, D, FF, M in (('23B w13', 64, 3072, 1536, 32768 * 4), ('23B w2', 64, 3072, 1536, 32768 * 4), ('7B w13', 44, 2048, 1024, 32768 * 4)):
    N, K = (2 * FF, D) if 'w13' in name else (D, FF)
    offs = (torch.arange(1, E + 1, device='cuda', dtype=torch.int32) * (M // E))
    x = torch.randn(M, K, device='cuda', dtype=torch.bfloat16); g = torch.randn(M, N, device='cuda', dtype=torch.bfloat16) * .01
    master = torch.zeros(E, N, K, device='cuda', dtype=torch.float32)
    def base():   # current path: bf16 grouped wgrad, then fp32 add into the master grad
        dw = torch._grouped_mm(g.t(), x, offs=offs)            # (E, N, K) bf16
        master.add_(dw)
    def gemm_only():
        torch._grouped_mm(g.t(), x, offs=offs)
    def fused():
        wgrad_acc_(master, x, g, offs)
    fl = 2 * M * N * K
    tb, tg, tf = bench(base), bench(gemm_only), bench(fused)
    ref = torch.zeros_like(master); ref.add_(torch._grouped_mm(g.t(), x, offs=offs).float())
    out = torch.zeros_like(master); wgrad_acc_(out, x, g, offs)
    ref2 = torch.stack([g[(offs[e-1] if e else 0):offs[e]].float().t() @ x[(offs[e-1] if e else 0):offs[e]].float() for e in range(E)])
    err_f = ((out - ref2).norm() / ref2.norm()).item(); err_b = ((ref - ref2).norm() / ref2.norm()).item()
    print(f'{name:8s} base(gemm+add) {tb*1e3:6.2f} ms [{fl/tb/1e12:5.0f} TF] | gemm only {tg*1e3:6.2f} ms [{fl/tg/1e12:5.0f} TF] | '
          f'fused {tf*1e3:6.2f} ms [{fl/tf/1e12:5.0f} TF] speedup vs base {tb/tf:.2f}x | rel err fused {err_f:.2e} base {err_b:.2e}', flush=True)
