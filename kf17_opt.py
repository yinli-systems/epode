"""NorMuon with its elementwise work fused into four Triton kernels (same formulas and state as kf13_opt.NorMuon).

The 7B profile (reports/profile7b.md): the optimizer phase is 0.51 s of a 10.2 s step, and only 0.13 s of it is the
Newton-Schulz GEMMs. kf13_opt runs ~12 separate full passes over the 6.8B matrix parameters plus ~10 tiny kernels per
parameter tensor (164 tensors). Here, per parameter tensor:
  _pre    g (fp32, x clip) -> bf16; buf <- lerp(buf, g, 1-momentum); u <- lerp(g, buf, momentum)      1 pass
  NS      o = orthogonalize(u)                                                                         unchanged
  _rowsq  q[row] = mean(o^2) over the row                                                              1 read of o
  _scale  v <- lerp(v, q, 1-beta2); d = sqrt(v)+1e-8; f[matrix] = 0.2*sqrt(rows*cols)/(||o/d||+1e-8)   rows only
          (||o/d||^2 = sum_rows q*cols/d^2: the second pass over o is not needed)
  _upd    o' = (o/d)*f; p <- p - lr*wd*p*[o'*p>0] - lr*o'                                              1 pass
Newton-Schulz returns a transposed view when rows > cols; the kernels read that layout directly (TR) instead of
copying it. Differences from kf13_opt are floating-point rounding only (measured by kf17_opt_test.py).
"""
import math
import numpy as np
import torch
import triton
import triton.language as tl

BR, BC, BLOCK = 64, 128, 8192


@triton.jit
def _pre(g_ptr, buf_ptr, u_ptr, n, clip, w1, w2, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    g = (tl.load(g_ptr + i, mask=m, other=0.0) * clip).to(tl.bfloat16).to(tl.float32)    # p.grad.bfloat16()
    b = tl.load(buf_ptr + i, mask=m, other=0.0).to(tl.float32)
    b = (b + w1 * (g - b)).to(tl.bfloat16)                                                # buf.lerp_(g, 1 - momentum)
    tl.store(buf_ptr + i, b, mask=m)
    b = b.to(tl.float32)
    tl.store(u_ptr + i, (b - (b - g) * w2).to(tl.bfloat16), mask=m)                       # g.lerp(buf, momentum)


@triton.jit
def _rowsq(o_ptr, q_ptr, NR, R: tl.constexpr, C: tl.constexpr, TR: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    gr = tl.program_id(0) * BR + tl.arange(0, BR)                 # global row = matrix * R + row
    rm = gr < NR
    b = gr // R
    r = gr % R
    acc = tl.zeros([BR], tl.float32)
    for c0 in range(0, C, BC):
        c = c0 + tl.arange(0, BC)
        m = rm[:, None] & (c[None, :] < C)
        if TR:                                                    # storage is (matrix, col, row)
            off = (b[:, None].to(tl.int64) * C + c[None, :]) * R + r[:, None]
        else:
            off = gr[:, None].to(tl.int64) * C + c[None, :]
        x = tl.load(o_ptr + off, mask=m, other=0.0).to(tl.float32)
        acc += tl.sum(x * x, axis=1)
    tl.store(q_ptr + gr, acc / C, mask=rm)


@triton.jit
def _scale(q_ptr, v_ptr, d_ptr, f_ptr, cf, w, k, R: tl.constexpr, BS: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BS], tl.float32)
    for r0 in range(0, R, BS):
        r = r0 + tl.arange(0, BS)
        m = r < R
        i = b * R + r
        q = tl.load(q_ptr + i, mask=m, other=0.0)
        v = tl.load(v_ptr + i, mask=m, other=1.0)
        v = v + w * (q - v)                                       # v.lerp_(mean(o^2), 1 - beta2)
        tl.store(v_ptr + i, v, mask=m)
        d = tl.sqrt(v) + 1e-8
        tl.store(d_ptr + i, d, mask=m)
        acc += tl.where(m, q * cf / (d * d), 0.0)
    tl.store(f_ptr + b, k / (tl.sqrt(tl.sum(acc, axis=0)) + 1e-8))


@triton.jit
def _upd(o_ptr, p_ptr, d_ptr, f_ptr, NR, lr, lrwd, R: tl.constexpr, C: tl.constexpr, TR: tl.constexpr, WD: tl.constexpr,
         BR: tl.constexpr, BC: tl.constexpr):
    gr = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    rm = gr < NR
    m = rm[:, None] & (c[None, :] < C)
    b = gr // R
    r = gr % R
    off_p = gr[:, None].to(tl.int64) * C + c[None, :]
    if TR:
        off_o = (b[:, None].to(tl.int64) * C + c[None, :]) * R + r[:, None]
    else:
        off_o = off_p
    o = tl.load(o_ptr + off_o, mask=m, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + gr, mask=rm, other=1.0)
    f = tl.load(f_ptr + b, mask=rm, other=0.0)
    o = (o / d[:, None]) * f[:, None]
    p = tl.load(p_ptr + off_p, mask=m, other=0.0)
    if WD:
        p = p - lrwd * tl.where(o * p > 0, p, 0.0)                # cautious decay: only where the update already shrinks p
    p = p - lr * o
    tl.store(p_ptr + off_p, p, mask=m)


class NorMuon17(torch.optim.Optimizer):
    def __init__(s, params, lr, momentum=0.95, beta2=0.95, wd=0.1, orthogonalize=None):
        super().__init__(params, dict(lr=lr, momentum=momentum, beta2=beta2, wd=wd))
        s.orthogonalize = orthogonalize

    def load_state_dict(s, state_dict):
        super().load_state_dict(state_dict)      # casts every state tensor to the parameter dtype
        for st in s.state.values():
            st['buf'] = st['buf'].bfloat16()

    @torch.no_grad()
    def step(s, clip=1.0):
        """clip: factor applied to every gradient (the clip_grad_norm coefficient), so no separate scaling pass is needed."""
        cd = triton.cdiv
        for g in s.param_groups:
            mom, b2 = g['momentum'], g['beta2']
            w1 = float(np.float32(1 - mom)); w2 = float(np.float32(1) - np.float32(mom)); wv = float(np.float32(1 - b2))
            for p in g['params']:
                if p.grad is None:
                    continue
                st = s.state[p]
                k = getattr(p, 'ns_split', 1)
                shp = p.shape
                rows, cols = shp[-2] // k, shp[-1]
                n = p.numel(); nb = n // (rows * cols); nr = nb * rows
                if 'buf' not in st:
                    st['buf'] = torch.zeros_like(p, dtype=torch.bfloat16)
                    st['v'] = torch.zeros(nb, rows, 1, device=p.device, dtype=torch.float32)
                buf, v, grad = st['buf'], st['v'], p.grad
                if not (grad.is_contiguous() and grad.dtype == torch.float32 and p.is_contiguous() and p.dtype == torch.float32
                        and buf.is_contiguous() and v.is_contiguous()):
                    raise RuntimeError('NorMuon17 needs contiguous fp32 parameters and gradients')
                u = torch.empty(n, device=p.device, dtype=torch.bfloat16)
                _pre[(cd(n, BLOCK),)](grad, buf, u, n, clip, w1, w2, BLOCK=BLOCK, num_warps=8)
                o = s.orthogonalize(u.view(nb, rows, cols))
                tr = not o.is_contiguous()
                ob = o.mT if tr else o                           # the contiguous storage behind o
                if not (ob.is_contiguous() and ob.dtype == torch.bfloat16 and o.shape == (nb, rows, cols)):
                    raise RuntimeError('NorMuon17: unexpected Newton-Schulz output layout')
                q = torch.empty(nr, device=p.device); d = torch.empty(nr, device=p.device); f = torch.empty(nb, device=p.device)
                _rowsq[(cd(nr, BR),)](ob, q, nr, R=rows, C=cols, TR=tr, BR=BR, BC=BC, num_warps=8)
                _scale[(nb,)](q, v, d, f, float(cols), wv, 0.2 * math.sqrt(rows * cols), R=rows, BS=1024, num_warps=4)
                _upd[(cd(nr, BR), cd(cols, BC))](ob, p.data, d, f, nr, g['lr'], g['lr'] * g['wd'], R=rows, C=cols, TR=tr,
                                                 WD=bool(g['wd']), BR=BR, BC=BC, num_warps=8)


def newton_schulz17(G, steps=5):
    """K.newton_schulz with the scalings folded into the GEMMs (baddbmm): X <- a X + (b A + c A A) X, A = X X^T."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = torch.baddbmm(X, torch.baddbmm(A, A, A, beta=b, alpha=c), X, beta=a, alpha=1.0)
    return X.mT if tr else X
