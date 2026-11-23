"""Small GPU correctness test of Keyframe FP8 paths (uses < 4 GB): FP8 linear and grouped GEMM vs bf16 reference,
and a full MoE layer fp8 vs bf16 (eager and compiled). Imports keyframe_train_next.py."""
import sys, torch, torch.nn.functional as F
sys.path.insert(0, "/workspace/keyframe")
import keyframe_train_next as kt
torch.manual_seed(0)
dev = "cuda"
def rel(a, b): return ((a.float() - b.float()).norm() / b.float().norm()).item()

# linear
x = torch.randn(4096, 1536, device=dev, dtype=torch.bfloat16, requires_grad=True)
w = (torch.randn(3072, 1536, device=dev) * 0.02).requires_grad_()
g = torch.randn(4096, 3072, device=dev, dtype=torch.bfloat16)
y8 = kt._F8Linear.apply(x, w); y8.backward(g); dx8, dw8 = x.grad.clone(), w.grad.clone(); x.grad = w.grad = None
yr = F.linear(x, w.bfloat16()); yr.backward(g)
print(f"linear  fwd {rel(y8, yr):.4f}  dx {rel(dx8, x.grad):.4f}  dw {rel(dw8, w.grad):.4f}")

# grouped
E, K, N = 8, 1536, 768
cnt = torch.tensor([16, 32, 16, 48, 160, 16, 64, 32], device=dev)
off = cnt.cumsum(0).to(torch.int32); M = int(cnt.sum())
x = torch.randn(M + 64, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
w = (torch.randn(E, N, K, device=dev) * 0.02).requires_grad_()
g = torch.randn(M + 64, N, device=dev, dtype=torch.bfloat16); g[M:] = 0
y8 = kt._F8GroupedMM.apply(x, w, off); y8.backward(g); dx8, dw8 = x.grad.clone(), w.grad.clone(); x.grad = w.grad = None
yr = torch._grouped_mm(x, w.bfloat16().transpose(-2, -1), offs=off); yr.backward(g)
print(f"grouped fwd {rel(y8[:M], yr[:M]):.4f}  dx {rel(dx8[:M], x.grad[:M]):.4f}  dw {rel(dw8, w.grad):.4f}")

# full MoE layer
c = kt.Cfg()
moe = kt.MoE(c).to(dev)
with torch.no_grad():
    moe.router.normal_(0, 0.02); moe.w13.normal_(0, 0.02); moe.w2.normal_(0, 0.02)
    for p in moe.shared.parameters(): p.normal_(0, 0.02)
xin = torch.randn(2, 2048, c.d, device=dev, dtype=torch.bfloat16)
def run(fp8, compiled):
    kt.FP8["moe"] = kt.FP8["dense"] = fp8
    m = torch.compile(moe, dynamic=False) if compiled else moe
    xx = xin.clone().requires_grad_()
    for p in moe.parameters(): p.grad = None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y, aux = m(xx)
    y.float().pow(2).mean().backward()
    return y.detach(), xx.grad, moe.w13.grad.clone(), moe.w2.grad.clone()
ref = run(False, False)
for comp in (False, True):
    out = run(True, comp)
    print(f"moe fp8 compiled={comp}: y {rel(out[0], ref[0]):.4f} dx {rel(out[1], ref[1]):.4f} dw13 {rel(out[2], ref[2]):.4f} dw2 {rel(out[3], ref[3]):.4f}")
print("peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
