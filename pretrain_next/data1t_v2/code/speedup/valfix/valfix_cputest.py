"""CPU reproduction of the lv2000_C val_error and its fix (speedup agent 2026-12-01). Mimics deepopt_attn.FusedPostProjAttn.forward:
a custom autograd.Function whose forward runs an inner op under torch.enable_grad() on detached leaves (as FA4 is run) and saves them."""
import torch, functools
class FA(torch.autograd.Function):                  # FA4's flash_attn_func is a Python autograd.Function that saves q, k, v, out, lse
    @staticmethod
    def forward(ctx, q):
        out = torch.tanh(q) * 2.0; ctx.save_for_backward(q, out); return out
    @staticmethod
    def backward(ctx, g):
        q, out = ctx.saved_tensors; return g * 2.0 * (1 - torch.tanh(q) ** 2)
class Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        q = x @ w
        with torch.enable_grad():
            qd = q.detach().requires_grad_(True)
            fa = FA.apply(qd)                          # stands in for run_fa4 (saves its inputs for backward)
        y = fa.detach() + 1.0
        ctx.save_for_backward(x, w, qd, fa)
        return y
    @staticmethod
    def backward(ctx, dy):
        x, w, qd, fa = ctx.saved_tensors
        with torch.enable_grad():
            dq, = torch.autograd.grad(fa, (qd,), dy)
        return dq @ w.t(), x.t() @ dq
@torch.inference_mode()
def logprobs(x, w): return Fused.apply(x, w).sum()
torch.manual_seed(0); x = torch.randn(8, 16); w = torch.randn(16, 16, requires_grad=True)
try:
    logprobs(x, w); print("inference_mode: no error (unexpected)")
except RuntimeError as e:
    print("inference_mode ->", str(e)[:90])
assert hasattr(logprobs, "__wrapped__")
with torch.no_grad():
    v_fix = logprobs.__wrapped__(x, w)
print("no_grad + __wrapped__ ->", float(v_fix), "requires_grad", v_fix.requires_grad, "is_inference", v_fix.is_inference())
# value equals the grad-enabled forward
print("same value as training forward:", torch.equal(v_fix, Fused.apply(x, w).sum().detach()))
# training trajectory untouched: two SGD steps with and without a val call in between are bit-identical
def train(val):
    torch.manual_seed(1); w = torch.randn(16, 16, requires_grad=True); xs = [torch.randn(8, 16) for _ in range(3)]
    for i, xb in enumerate(xs):
        loss = Fused.apply(xb, w).pow(2).mean(); loss.backward()
        with torch.no_grad(): w -= 0.1 * w.grad; w.grad = None
        if val and i == 1:
            with torch.no_grad(): logprobs.__wrapped__(xs[0], w)
    return w.detach().clone()
print("trajectory bit-identical with/without val:", torch.equal(train(False), train(True)))
