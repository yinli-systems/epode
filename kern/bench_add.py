import torch, time
from fast_add import add_bf16_into_f32_
def bench(f, n=30):
    for _ in range(3): f()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n
for name, shape in (('23B w13', (64, 3072, 3072)), ('23B w2', (64, 3072, 1536)), ('7B w13', (44, 2048, 2048))):
    o = torch.zeros(shape, device='cuda'); g = torch.randn(shape, device='cuda', dtype=torch.bfloat16)
    nb = o.numel() * 10
    tt = bench(lambda: o.add_(g)); tf = bench(lambda: add_bf16_into_f32_(o, g))
    r = torch.zeros(shape, device='cuda'); r.add_(g); f = torch.zeros(shape, device='cuda'); add_bf16_into_f32_(f, g)
    print(f'{name:8s} torch add_ {tt*1e3:6.3f} ms ({nb/tt/1e12:4.1f} TB/s) | triton {tf*1e3:6.3f} ms ({nb/tf/1e12:4.1f} TB/s) | {tt/tf:.2f}x | exact {torch.equal(r, f)}', flush=True)
