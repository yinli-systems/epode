import torch, time
from moe_fp8 import FP8Experts, gather_quant, TILE
from fp8_grouped import tile_experts
from swiglu14 import gated_swiglu
torch.manual_seed(0)
def setup(N, d, Fd, E, k):
    x = torch.randn(N, d, device='cuda', dtype=torch.bfloat16)
    idx = torch.stack([torch.randperm(E, device='cuda')[:k] for _ in range(1)]).repeat(N, 1)
    idx = torch.argsort(torch.rand(N, E, device='cuda') + torch.linspace(0, .3, E, device='cuda'), dim=1)[:, :k]   # uneven loads
    w = torch.rand(N, k, device='cuda'); w = w / w.sum(-1, keepdim=True)
    flat = idx.reshape(-1); order = torch.argsort(flat, stable=True)
    ci = torch.bincount(flat, minlength=E); pc = ((ci + TILE - 1) // TILE * TILE).clamp(min=TILE)
    Mp = N * k + TILE * E; pend = pc.cumsum(0); pend[-1:].fill_(Mp); pstart = pend - pc
    e_sorted = flat[order]
    pos = pstart[e_sorted] + torch.arange(N * k, device='cuda') - (ci.cumsum(0) - ci)[e_sorted]
    src = torch.full((Mp,), N, dtype=torch.int64, device='cuda').index_copy_(0, pos, order // k)
    inv_p = torch.empty_like(pos).scatter_(0, order, pos); offs = pend.to(torch.int32); te = tile_experts(offs, Mp)
    wp = torch.zeros(Mp, device='cuda', dtype=torch.bfloat16).index_copy(0, pos, w.reshape(-1)[order].to(torch.bfloat16)).unsqueeze(-1)
    w13 = (torch.randn(E, 2 * Fd, d, device='cuda') * d ** -.5).bfloat16(); w2 = (torch.randn(E, d, Fd, device='cuda') * Fd ** -.5).bfloat16()
    return x, wp, w13, w2, src, inv_p, offs, te
import keyframe_train_take5_v4 as K
def ref(x, wp, w13, w2, src, inv_p, offs, te, k):      # the trainer's bf16 path (moe14): gather-only autograd, fused SwiGLU
    xp = K._GatherPad.apply(x, src, inv_p, k)
    h = torch._grouped_mm(xp, w13.transpose(-2, -1), offs=offs)
    y = gated_swiglu(h.contiguous(), wp)
    o = torch._grouped_mm(y, w2.transpose(-2, -1), offs=offs)
    return K._CombinePad.apply(o, inv_p, src, k)
def bench(f, n=10):
    for _ in range(3): f()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
for name, N, d, Fd, E, k in (('23B', 32768, 3072, 1536, 64, 4), ('7B', 32768, 2048, 1024, 44, 4)):
    x, wp, w13, w2, src, inv_p, offs, te = setup(N, d, Fd, E, k)
    gy = torch.randn(N, d, device='cuda', dtype=torch.bfloat16) * .01
    outs = {}
    for tag, fn in (('ref', lambda a, b, c, e: ref(a, b, c, e, src, inv_p, offs, te, k)), ('fp8', lambda a, b, c, e: FP8Experts.apply(a, b, c, e, src, inv_p, offs, te, k))):
        xs, wps, a13, a2 = [t.clone().requires_grad_() for t in (x, wp, w13, w2)]
        y = fn(xs, wps, a13, a2); y.backward(gy)
        outs[tag] = (y, xs.grad, wps.grad, a13.grad, a2.grad)
        def step(fn=fn):
            xs, wps, a13, a2 = [t.detach().requires_grad_() for t in (x, wp, w13, w2)]
            fn(xs, wps, a13, a2).backward(gy)
        outs[tag + '_t'] = bench(step)
    r, f = outs['ref'], outs['fp8']
    print(f'{name}: fwd+bwd bf16 {outs["ref_t"]*1e3:.2f} ms | fp8 {outs["fp8_t"]*1e3:.2f} ms | speedup {outs["ref_t"]/outs["fp8_t"]:.2f}x | '
          f'relerr y {rel(f[0], r[0]):.3f} dx {rel(f[1], r[1]):.3f} dgate {rel(f[2], r[2]):.3f} dw13 {rel(f[3], r[3]):.3f} dw2 {rel(f[4], r[4]):.3f}', flush=True)

