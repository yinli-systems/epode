"""MoE layer (padded layout) vs naive per-expert fp32 reference, with experts forced empty (middle + last)."""
import sys, torch, torch.nn.functional as F
sys.path.insert(0, "/workspace/keyframe")
import keyframe_train_padfix as kt
torch.manual_seed(0)
c = kt.Cfg(); m = kt.MoE(c).cuda()
with torch.no_grad():
    m.router.normal_(0, 0.02); m.w13.normal_(0, 0.02); m.w2.normal_(0, 0.02)
    for p in m.shared.parameters(): p.normal_(0, 0.02)
    EMPTY = [5, 30, 31, 63]
    m.bias[EMPTY] = -100.0                                    # never selected
x = torch.randn(2, 4096, c.d, device="cuda", dtype=torch.bfloat16)

def ref(xx):
    x2 = xx.reshape(-1, c.d).float()
    sc = torch.sigmoid(x2 @ m.router.float().t())
    idx = torch.topk(sc + m.bias, c.top_k, -1).indices
    w = sc.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
    y = torch.zeros_like(x2)
    for e in range(c.n_exp):
        t, j = (idx == e).nonzero(as_tuple=True)
        if t.numel() == 0: continue
        a, b = (x2[t] @ m.w13[e].float().t()).chunk(2, -1)
        y.index_add_(0, t, (F.silu(a) * b) @ m.w2[e].float().t() * w[t, j, None])
    sh = m.shared
    a, b = (x2 @ sh.w13.weight.float().t()).chunk(2, -1)
    return (y + (F.silu(a) * b) @ sh.w2.weight.float().t()).view(xx.shape)

def grads(fn, compiled=False):
    for p in m.parameters(): p.grad = None
    xx = x.clone().requires_grad_()
    f = torch.compile(fn, dynamic=False) if compiled else fn
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=fn is not ref):
        out = f(xx)
    y = out[0] if isinstance(out, tuple) else out
    y.float().pow(2).mean().backward()
    return [y.detach().float(), xx.grad.float()] + [p.grad.float().clone() for p in m.parameters()]

R = grads(ref)
for comp in (False, True):
    G = grads(m, comp)
    names = ["y", "dx"] + [n for n, _ in m.named_parameters()]
    print(f"compiled={comp}", {n: round(((g - r).norm() / r.norm().clamp(min=1e-30)).item(), 4) for n, g, r in zip(names, G, R)})
    print("  empty-expert grads exactly zero:", all(G[names.index(n)][EMPTY].abs().max().item() == 0 for n in ("w13", "w2")))
torch.cuda.synchronize(); print("PADFIX_OK")
