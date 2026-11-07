"""Fused gated SwiGLU for the MoE expert path: y = silu(a) * b * w, with h = [a | b] and a per-row gate weight w.

Inductor splits the backward of `F.silu(a) * b * wp` into a pointwise kernel plus a row reduction for dw and reads h
twice; at the 1B's training shape (525K rows x 320) it runs near 2.3 TB/s. Here one Triton kernel per direction keeps
each row tile in registers: forward reads h and w once and writes y; backward reads h, w and dy once and writes dh and
dw (the gate gradient is a dot over the row, so it needs no second pass). Registered as a torch.library custom op with
autograd, so torch.compile keeps it inside the compiled block graph.
"""
import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _fwd(h_ptr, w_ptr, y_ptr, M, F: tl.constexpr, BF: tl.constexpr, BM: tl.constexpr, HAS_W: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, BF)
    rm, cm = rows[:, None] < M, cols[None, :] < F
    m = rm & cm
    base = rows[:, None].to(tl.int64) * (2 * F) + cols[None, :]
    a = tl.load(h_ptr + base, mask=m, other=0.).to(tl.float32)
    b = tl.load(h_ptr + base + F, mask=m, other=0.).to(tl.float32)
    y = a * tl.sigmoid(a) * b
    if HAS_W:
        y = y * tl.load(w_ptr + rows, mask=rows < M, other=0.).to(tl.float32)[:, None]
    tl.store(y_ptr + rows[:, None].to(tl.int64) * F + cols[None, :], y.to(y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _bwd(h_ptr, w_ptr, g_ptr, dh_ptr, dw_ptr, M, F: tl.constexpr, BF: tl.constexpr, BM: tl.constexpr, HAS_W: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, BF)
    m = (rows[:, None] < M) & (cols[None, :] < F)
    r64 = rows[:, None].to(tl.int64)
    base = r64 * (2 * F) + cols[None, :]
    a = tl.load(h_ptr + base, mask=m, other=0.).to(tl.float32)
    b = tl.load(h_ptr + base + F, mask=m, other=0.).to(tl.float32)
    g = tl.load(g_ptr + r64 * F + cols[None, :], mask=m, other=0.).to(tl.float32)
    s = tl.sigmoid(a)
    sa = a * s
    if HAS_W:
        gw = g * tl.load(w_ptr + rows, mask=rows < M, other=0.).to(tl.float32)[:, None]
        tl.store(dw_ptr + rows, tl.sum(g * sa * b, axis=1).to(dw_ptr.dtype.element_ty), mask=rows < M)
    else:
        gw = g
    da = gw * b * (s + sa * (1 - s))
    db = gw * sa
    tl.store(dh_ptr + base, da.to(dh_ptr.dtype.element_ty), mask=m)
    tl.store(dh_ptr + base + F, db.to(dh_ptr.dtype.element_ty), mask=m)


def _cfg(F):
    BF = triton.next_power_of_2(F)
    BM = max(1, 4096 // BF)
    return BF, BM


@triton_op('kf14::gated_swiglu', mutates_args=())
def gated_swiglu(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """h (M, 2F) contiguous, w (M, 1) -> (M, F) in h's dtype."""
    M, F2 = h.shape
    F = F2 // 2
    y = torch.empty((M, F), device=h.device, dtype=h.dtype)
    BF, BM = _cfg(F)
    wrap_triton(_fwd)[(triton.cdiv(M, BM),)](h, w, y, M, F, BF, BM, True, num_warps=8)
    return y


@triton_op('kf14::gated_swiglu_bwd', mutates_args=())
def gated_swiglu_bwd(h: torch.Tensor, w: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, F2 = h.shape
    F = F2 // 2
    dh = torch.empty_like(h)
    dw = torch.empty((M, 1), device=h.device, dtype=w.dtype)
    BF, BM = _cfg(F)
    wrap_triton(_bwd)[(triton.cdiv(M, BM),)](h, w, g.contiguous(), dh, dw, M, F, BF, BM, True, num_warps=8)
    return dh, dw


def _setup(ctx, inputs, output):
    h, w = inputs
    ctx.save_for_backward(h, w)


def _backward(ctx, g):
    h, w = ctx.saved_tensors
    dh, dw = gated_swiglu_bwd(h, w, g)
    return dh, dw


gated_swiglu.register_autograd(_backward, setup_context=_setup)


@triton_op('kf14::swiglu', mutates_args=())
def swiglu(h: torch.Tensor) -> torch.Tensor:
    """h (M, 2F) contiguous -> silu(a) * b, (M, F)."""
    M, F2 = h.shape
    F = F2 // 2
    y = torch.empty((M, F), device=h.device, dtype=h.dtype)
    BF, BM = _cfg(F)
    wrap_triton(_fwd)[(triton.cdiv(M, BM),)](h, h, y, M, F, BF, BM, False, num_warps=8)
    return y


@triton_op('kf14::swiglu_bwd', mutates_args=())
def swiglu_bwd(h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    M, F2 = h.shape
    F = F2 // 2
    dh = torch.empty_like(h)
    BF, BM = _cfg(F)
    wrap_triton(_bwd)[(triton.cdiv(M, BM),)](h, h, g.contiguous(), dh, h, M, F, BF, BM, False, num_warps=8)
    return dh


def _setup1(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _backward1(ctx, g):
    h, = ctx.saved_tensors
    return swiglu_bwd(h, g)


swiglu.register_autograd(_backward1, setup_context=_setup1)


def reference(h, w):
    a, b = h.chunk(2, -1)
    return torch.nn.functional.silu(a) * b * w


if __name__ == '__main__':
    import sys, time
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 32 * 4096 * 4 + 16 * 48
    F = int(sys.argv[2]) if len(sys.argv) > 2 else 320
    torch.manual_seed(0)
    h = torch.randn(M, 2 * F, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    w = torch.rand(M, 1, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(M, F, device='cuda', dtype=torch.bfloat16)

    def run(fn):
        h.grad = w.grad = None
        y = fn(h, w); y.backward(g)
        return y, h.grad.clone(), w.grad.clone()

    ref_c = torch.compile(reference)
    yr, dhr, dwr = run(ref_c)
    yf, dhf, dwf = run(gated_swiglu)
    rel = lambda x, y: ((x.float() - y.float()).norm() / y.float().norm()).item()
    print(f'rel err y {rel(yf, yr):.2e} dh {rel(dhf, dhr):.2e} dw {rel(dwf, dwr):.2e}')

    def t(fn, n=20):
        for _ in range(3):
            run(fn)
        torch.cuda.synchronize(); s = time.perf_counter()
        for _ in range(n):
            run(fn)
        torch.cuda.synchronize(); return (time.perf_counter() - s) / n * 1e3
    tr, tf = t(ref_c), t(gated_swiglu)
    gb = (M * 2 * F * 2 + M * 2 + M * F * 2) + (M * 2 * F * 2 * 2 + M * 2 * 2 + M * F * 2)   # fwd + bwd bytes, ideal
    print(f'M {M} F {F}  inductor fwd+bwd {tr:.3f} ms  fused {tf:.3f} ms  speedup {tr / tf:.2f}x  fused {gb / tf / 1e9:.0f} GB/s ideal-bytes')
    x = torch.empty(2 << 30, device='cuda', dtype=torch.uint8); yb = torch.empty_like(x)
    for _ in range(3):
        yb.copy_(x)
    torch.cuda.synchronize(); s = time.perf_counter()
    for _ in range(20):
        yb.copy_(x)
    torch.cuda.synchronize(); print(f'copy bandwidth {2 * x.numel() * 20 / (time.perf_counter() - s) / 1e12:.2f} TB/s')
