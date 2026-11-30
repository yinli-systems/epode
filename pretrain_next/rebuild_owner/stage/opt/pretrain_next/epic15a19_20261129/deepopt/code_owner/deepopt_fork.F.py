"""deepopt: fused RMSNorm "fork" ops for the dtype boundary of the C block (opt-in: DEEPOPT_FORK=1, install(model)).

Why (profile results/prof_base_cpu29.json): under autocast every RMSNorm returns FP32. Each consumer casts it to BF16 on its
own (TE qg: eager .bfloat16(); kv: compiled cast; experts and shared expert: one cast each), and in backward every cast
becomes a BF16->FP32 copy; the FP32 grads are then summed by autograd (FP32 add) before the RMSNorm backward. Per MoE layer and
micro 12 that is ~1.9 ms of copies / adds (~10% of the layer).

Here one Triton kernel per direction does the same arithmetic:
  forward   (optional residual add x+a rounded to BF16, as the BF16 residual stream does), FP32 RMSNorm (eps = FP32 eps,
            weight FP32, same formula), then the BF16 copies each consumer used to make for itself (and the FP32 copy for
            the router, which reads FP32) -- separate output tensors, so autograd keeps one gradient per consumer.
  backward  g = sum of the consumers' gradients in FP32 (each BF16 grad widened exactly, as the cast backward did), the RMSNorm
            backward in FP32, plus the residual-stream gradient of the add output (n2 only, fused as the compiled kernel did),
            rounded to BF16 once; dW as FP32 partial sums (+ one torch.sum).
Values equal the original path up to FP32 summation order (reductions over D, the order of the 2-3 consumer gradients, the
dW reduction over rows). No precision is lowered: every sum that was FP32 stays FP32, no extra BF16 rounding is added.
"""
import os
import sys
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

EPS32 = float(torch.finfo(torch.float32).eps)
INTERP = os.environ.get('TRITON_INTERPRET') == '1'   # Triton interpreter has no libdevice (CPU tests only)
ROUTE = os.environ.get('DEEPOPT_ROUTE') == '1'
if ROUTE:
    import deepopt_route as DR
RPOST = ROUTE and os.environ.get('DEEPOPT_RPOST') == '1'
if RPOST:
    import deepopt_rpost as DRP
ATTN = os.environ.get('DEEPOPT_ATTN') == '1'
RESADD = os.environ.get('DEEPOPT_RESADD') == '1'   # MoE block: residual + routed + shared in one expression (one kernel)
RLIN = os.environ.get('DEEPOPT_RLIN') == '1'       # router linear whose backward reuses h_experts (= bf16(h32), bit-identical)


class _RouterLinear(torch.autograd.Function):
    """logits = h32 @ router^T in FP32 (TF32 mm, autocast off), exactly as the original forward. Backward = the graph AOT builds
    today for that line (backward runs under the outer BF16 autocast): d_router = fp32(bf16(dlog)^T @ bf16(h32)),
    d_h32 = fp32(bf16(dlog) @ bf16(router)). bf16(h32) is the fork's h_experts output bit for bit, so it is saved instead
    of a fresh BF16 copy of h32 (one [N, D] cast and its activation memory per MoE layer and micro)."""
    @staticmethod
    def forward(ctx, h32, router, hb):
        with torch.autocast('cuda', enabled=False):
            out = torch.nn.functional.linear(h32, router.float())
        ctx.save_for_backward(hb, router)
        return out

    @staticmethod
    def backward(ctx, dlog):
        hb, router = ctx.saved_tensors
        d_router = torch.mm(dlog.t().to(torch.bfloat16), hb).to(torch.float32)
        d_h32 = torch.mm(dlog.to(torch.bfloat16), router.to(torch.bfloat16)).to(torch.float32)
        return d_h32, d_router, None
if ATTN:
    import deepopt_attn as DA


@triton.jit
def _fwd(X, A, W, XM, H32, HB1, HB2, RSTD, M, D: tl.constexpr, eps, HAS_A: tl.constexpr, W32: tl.constexpr,
         NBF: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr, INTERP_K: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = rows < M
    c = tl.arange(0, BD); cm = c < D
    m = rm[:, None] & cm[None, :]
    off = rows.to(tl.int64)[:, None] * D + c[None, :]
    x = tl.load(X + off, mask=m, other=0.).to(tl.float32)
    if HAS_A:
        a = tl.load(A + off, mask=m, other=0.).to(tl.float32)
        xm = (x + a).to(tl.bfloat16)                       # bf16 + bf16 -> bf16 (one rounding, as torch)
        tl.store(XM + off, xm, mask=m)
        x = xm.to(tl.float32)
    ms = tl.sum(x * x, axis=1) / D
    if INTERP_K:
        r = tl.rsqrt(ms + eps)
    else:
        r = libdevice.rsqrt(ms + eps)
    tl.store(RSTD + rows, r, mask=rm)
    w = tl.load(W + c, mask=cm, other=0.).to(tl.float32)
    h = (x * r[:, None]) * w[None, :]
    if W32:
        tl.store(H32 + off, h, mask=m)
    hb = h.to(tl.bfloat16)
    if NBF >= 1:
        tl.store(HB1 + off, hb, mask=m)
    if NBF >= 2:
        tl.store(HB2 + off, hb, mask=m)


@triton.jit
def _bwd(X, W, RSTD, G1, G2, G32, GRES, DX, DWP, M, D: tl.constexpr, NG16: tl.constexpr, HAS_G32: tl.constexpr,
         HAS_RES: tl.constexpr, ROWS: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, BD); cm = c < D
    w = tl.load(W + c, mask=cm, other=0.).to(tl.float32)
    dw = tl.zeros([BD], dtype=tl.float32)
    for i in range(0, ROWS, BR):
        rows = pid * ROWS + i + tl.arange(0, BR)
        rm = rows < M
        m = rm[:, None] & cm[None, :]
        off = rows.to(tl.int64)[:, None] * D + c[None, :]
        x = tl.load(X + off, mask=m, other=0.).to(tl.float32)
        r = tl.load(RSTD + rows, mask=rm, other=0.)
        g = tl.zeros([BR, BD], dtype=tl.float32)
        if HAS_G32:
            g += tl.load(G32 + off, mask=m, other=0.)
        if NG16 >= 1:
            g += tl.load(G1 + off, mask=m, other=0.).to(tl.float32)
        if NG16 >= 2:
            g += tl.load(G2 + off, mask=m, other=0.).to(tl.float32)
        xh = x * r[:, None]
        gw = g * w[None, :]
        cdot = tl.sum(gw * xh, axis=1) / D
        dx = r[:, None] * (gw - xh * cdot[:, None])
        if HAS_RES:
            dx += tl.load(GRES + off, mask=m, other=0.).to(tl.float32)
        tl.store(DX + off, dx.to(tl.bfloat16), mask=m)
        dw += tl.sum(g * xh, axis=0)
    tl.store(DWP + pid.to(tl.int64) * D + c, dw, mask=cm)


def _cfg(name, default):
    return tuple(int(v) for v in os.environ.get(name, default).split(','))


# tile configs picked by tools/bench_fork_cfg.py (M=49152, D=3072; results/bench_fork_cfg.json): fwd 2 rows x 4 warps;
# bwd with two BF16 grads (n1) 32 rows/program, 1 row at a time, 16 warps; bwd with FP32 + BF16 grads + residual (n2) 16 rows, 4 at a time.
FWD_BR, FWD_WARPS = _cfg('DEEPOPT_FORK_FWD', '2,4')
BWD_ROWS, BWD_BR, BWD_WARPS = _cfg('DEEPOPT_FORK_BWD', '32,1,16')
BWD3_ROWS, BWD3_BR, BWD3_WARPS = _cfg('DEEPOPT_FORK_BWD3', '16,4,16')


def _launch_fwd(x, a, w, nbf, w32, br=None, warps=None):
    br, warps = br or FWD_BR, warps or FWD_WARPS
    x, w = x.contiguous(), w.contiguous()
    a = a.contiguous() if a is not None else None
    if x.dtype != torch.bfloat16 or (a is not None and a.dtype != torch.bfloat16) or w.dtype != torch.float32 or x.ndim != 2:
        raise RuntimeError('deepopt_fork: expects 2-D BF16 activations and an FP32 weight')
    M, D = x.shape
    BD = triton.next_power_of_2(D)
    xm = torch.empty_like(x) if a is not None else None
    h32 = torch.empty((M, D), device=x.device, dtype=torch.float32) if w32 else None
    hb = [torch.empty((M, D), device=x.device, dtype=torch.bfloat16) for _ in range(nbf)]
    rstd = torch.empty((M,), device=x.device, dtype=torch.float32)
    _fwd[(triton.cdiv(M, br),)](x, a if a is not None else x, w, xm if xm is not None else x, h32 if w32 else rstd,
               hb[0] if nbf >= 1 else x, hb[1] if nbf >= 2 else x, rstd, M, D, EPS32,
               HAS_A=a is not None, W32=w32, NBF=nbf, BR=br, BD=BD, INTERP_K=INTERP, num_warps=warps)
    return xm, h32, hb, rstd


def _launch_bwd(xs, w, rstd, g16, g32, gres, rows=None, br=None, warps=None):
    rows, br, warps = rows or BWD_ROWS, br or BWD_BR, warps or BWD_WARPS
    xs, w, rstd = xs.contiguous(), w.contiguous(), rstd.contiguous()
    g16 = [None if g is None else g.contiguous() for g in g16]
    g32 = None if g32 is None else g32.contiguous()
    gres = None if gres is None else gres.contiguous()
    if any(g is not None and g.dtype != torch.bfloat16 for g in g16 + [gres]) or (g32 is not None and g32.dtype != torch.float32):
        raise RuntimeError('deepopt_fork: unexpected gradient dtype')
    M, D = xs.shape
    BD = triton.next_power_of_2(D)
    dx = torch.empty_like(xs)
    nprog = triton.cdiv(M, rows)
    dwp = torch.empty((nprog, D), device=xs.device, dtype=torch.float32)
    g16 = [g for g in g16 if g is not None]
    _bwd[(nprog,)](xs, w, rstd, g16[0] if len(g16) >= 1 else xs, g16[1] if len(g16) >= 2 else xs,
                   g32 if g32 is not None else rstd, gres if gres is not None else xs, dx, dwp, M, D,
                   NG16=len(g16), HAS_G32=g32 is not None, HAS_RES=gres is not None, ROWS=rows, BR=br, BD=BD,
                   num_warps=warps)
    return dx, dwp.sum(0)


# ---------------------------------------------------------------- custom ops (opaque to inductor, traceable by dynamo/AOT)
@torch.library.custom_op('deepopt::fork2', mutates_args=())
def fork2(x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """n1: x (M,D) bf16 -> (h_qg bf16, h_kv bf16, rstd)."""
    _, _, hb, rstd = _launch_fwd(x, None, w, 2, False)
    return hb[0], hb[1], rstd


@fork2.register_fake
def _(x, w):
    M, D = x.shape
    return x.new_empty((M, D)), x.new_empty((M, D)), x.new_empty((M,), dtype=torch.float32)


@torch.library.custom_op('deepopt::addfork3', mutates_args=())
def addfork3(x: torch.Tensor, a: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """n2 of a MoE block: xm = x + a (bf16), h = norm(xm): (xm, h_router fp32, h_experts bf16, h_shared bf16, rstd)."""
    xm, h32, hb, rstd = _launch_fwd(x, a, w, 2, True)
    return xm, h32, hb[0], hb[1], rstd


@addfork3.register_fake
def _(x, a, w):
    M, D = x.shape
    return (x.new_empty((M, D)), x.new_empty((M, D), dtype=torch.float32), x.new_empty((M, D)), x.new_empty((M, D)),
            x.new_empty((M,), dtype=torch.float32))


@torch.library.custom_op('deepopt::addfork1', mutates_args=())
def addfork1(x: torch.Tensor, a: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """n2 of a dense block: (xm, h bf16 for the dense FFN, rstd)."""
    xm, _, hb, rstd = _launch_fwd(x, a, w, 1, False)
    return xm, hb[0], rstd


@addfork1.register_fake
def _(x, a, w):
    M, D = x.shape
    return x.new_empty((M, D)), x.new_empty((M, D)), x.new_empty((M,), dtype=torch.float32)


@torch.library.custom_op('deepopt::fork_bwd', mutates_args=())
def fork_bwd(xs: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor, g1: torch.Tensor | None, g2: torch.Tensor | None,
             g32: torch.Tensor | None, gres: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    if g32 is None and gres is None:
        return _launch_bwd(xs, w, rstd, [g1, g2], g32, gres)
    return _launch_bwd(xs, w, rstd, [g1, g2], g32, gres, BWD3_ROWS, BWD3_BR, BWD3_WARPS)


@fork_bwd.register_fake
def _(xs, w, rstd, g1, g2, g32, gres):
    return torch.empty_like(xs), w.new_empty(w.shape, dtype=torch.float32)


def _c(g):
    return None if g is None else g.contiguous()


def _setup2(ctx, inputs, output):
    x, w = inputs
    ctx.save_for_backward(x, w, output[2])


def _bwd2(ctx, g1, g2, grstd):
    x, w, rstd = ctx.saved_tensors
    dx, dw = fork_bwd(x, w, rstd, _c(g1), _c(g2), None, None)
    return dx, dw.to(w.dtype)


fork2.register_autograd(_bwd2, setup_context=_setup2)


def _setup3(ctx, inputs, output):
    x, a, w = inputs
    ctx.save_for_backward(output[0], w, output[4])


def _bwd3(ctx, gxm, g32, ge, gs, grstd):
    xm, w, rstd = ctx.saved_tensors
    dx, dw = fork_bwd(xm, w, rstd, _c(ge), _c(gs), _c(g32), _c(gxm))
    return dx, dx, dw.to(w.dtype)              # d(x+a)/dx = d(x+a)/da = 1: both get the same BF16 gradient (as before)


addfork3.register_autograd(_bwd3, setup_context=_setup3)


def _setup1(ctx, inputs, output):
    x, a, w = inputs
    ctx.save_for_backward(output[0], w, output[2])


def _bwd1(ctx, gxm, gh, grstd):
    xm, w, rstd = ctx.saved_tensors
    dx, dw = fork_bwd(xm, w, rstd, _c(gh), None, None, _c(gxm))
    return dx, dx, dw.to(w.dtype)


addfork1.register_autograd(_bwd1, setup_context=_setup1)


# ---------------------------------------------------------------- model patches
def _check_norm(n):
    if not (isinstance(n, torch.nn.RMSNorm) and n.eps is None and n.elementwise_affine and n.weight.dtype == torch.float32):
        raise RuntimeError('deepopt_fork: unexpected RMSNorm configuration')


def install(model, K, backend, OCB):
    """Patch Block.forward, the FA4 attention forward and the owner MoE forward of `model`'s blocks (class-level for
    Block/Attn, instance-level for the MoE modules that OCB.install_cached_moe already bound)."""
    from types import MethodType
    for b in model.blocks:
        _check_norm(b.n1); _check_norm(b.n2)

    QK = sys.modules.get('qk_norm_rope')
    if QK is None or getattr(K.Attn.forward, '__module__', '') != 'qk_norm_rope':
        raise RuntimeError('deepopt_fork: expects the KF_QK_FUSED attention forward (qk_norm_rope.install)')
    cl = dict(zip(K.Attn.forward.__code__.co_freevars, (c.cell_contents for c in K.Attn.forward.__closure__)))
    if cl.get('packed') or cl.get('round_norm') or cl.get('round_grad'):
        raise RuntimeError('deepopt_fork: validated only for packed=False, round_norm=False, round_grad=False')
    qk_eps = float(cl['eps'])

    def attn_forward2(s, ha, hb, cos, sin, mask, v1):
        # = qk_norm_rope.install(...).forward (packed=False) with the qg input ha and the kv input hb (identical BF16 values)
        c, bsz, t = s.c, ha.shape[0], ha.shape[1]
        qwidth, kwid = c.n_head * c.head_dim, c.n_kv * c.head_dim
        q, gate = K.lin(ha, s.wqg.weight).split(qwidth, -1)
        key, value = K.lin(hb, s.wkv.weight).split(kwid, -1)
        eq = qk_eps if s.qn.eps is None else float(s.qn.eps)
        ek = qk_eps if s.kn.eps is None else float(s.kn.eps)
        if eq != ek:
            raise ValueError("Q/K fusion requires matching normalization eps")
        q, key = QK.qk_norm_rope(q.view(bsz, t, c.n_head, c.head_dim), key.view(bsz, t, c.n_kv, c.head_dim),
                                 s.qn.weight, s.kn.weight, cos, sin, eq, False, False)
        value = value.view(bsz, t, c.n_kv, c.head_dim)
        if v1 is None:
            v1 = value
        else:
            value = torch.lerp(value.float(), v1.float(), s.lam)
        out = backend.run_fa4(q.reshape(-1, c.n_head, c.head_dim), key.reshape(-1, c.n_kv, c.head_dim),
                              value.bfloat16().reshape(-1, c.n_kv, c.head_dim), mask)
        out = out.reshape(bsz, t, -1) * torch.sigmoid(gate)
        return K.lin(out, s.wo.weight), v1

    def attn_forward3(s, ha, hb, cos, sin, mask, v1):
        # deepopt_attn: projections as before; QK norm/RoPE + v mixing + FA4 + gate in one autograd node, no split/cat copies
        c = s.c
        qg = K.lin(ha, s.wqg.weight)
        kv = K.lin(hb, s.wkv.weight)
        eq = qk_eps if s.qn.eps is None else float(s.qn.eps)
        ek = qk_eps if s.kn.eps is None else float(s.kn.eps)
        if eq != ek:
            raise ValueError("Q/K fusion requires matching normalization eps")
        y, v1 = DA.fused_post_proj_attn(qg, kv, s.qn.weight, s.kn.weight, cos, sin, v1, s.lam if v1 is not None else None,
                                        mask, eq, c.n_head, c.n_kv, c.head_dim, backend.run_fa4)
        return K.lin(y, s.wo.weight), v1

    def moe_forward3(s, h32, he, hs, shp, xres=None):
        # = owner_cache_backend_generic._cached_moe_forward with x.float() -> h32, x.bfloat16() -> he (experts) / hs (shared)
        r = s._owner_cache_registry
        r.runtime.load(); M = r.runtime.M
        c = s.c
        OCB.require(tuple(s.w13.shape) == (c.n_exp, 2 * c.exp_ff, c.d) and tuple(s.w2.shape) == (c.n_exp, c.d, c.exp_ff)
                    and type(c.top_k) is int and 1 <= c.top_k <= c.n_exp and shp[-1] == c.d, "unsupported_moe_configuration")
        N, E, k = h32.size(0), c.n_exp, c.top_k
        OCB.require(N % 128 == 0, "unsupported_non_aligned_token_count")
        if RLIN:
            with torch.autocast("cuda", enabled=False):
                scores = torch.sigmoid(_RouterLinear.apply(h32, s.router, he))
        else:
            with torch.autocast("cuda", enabled=False):
                scores = torch.sigmoid(torch.nn.functional.linear(h32, s.router.float()))
        if ROUTE:                                   # deepopt_route: same selection / grouping, 3 Triton kernels
            # selection only: no gradient flows through top-k indices / grouping (as torch.topk(...).indices)
            idx, counts, inv, src, offsets = DR.route((scores + s.bias).detach(), k, M.TILE)
            Mp = N*k+M.TILE*E
            tile_e = M.tile_experts(offsets, Mp)
            if RPOST:                               # deepopt_rpost: gate weights + wp scatter + aux in one kernel each way
                wp, aux = DRP.rpost_fwd(scores, idx, inv, counts, Mp, E, k, float(c.aux_alpha))
            else:
                w = scores.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
                wp = torch.zeros(Mp, device=h32.device, dtype=torch.bfloat16).index_copy(
                    0, inv, w.reshape(-1).to(torch.bfloat16)).unsqueeze(-1)
                f = counts.detach()*(E/(N*k)); P = (scores/scores.sum(-1, keepdim=True)).mean(0)
                aux = c.aux_alpha*(f*P).sum()
            y = OCB.cached_experts(he, wp, s.w13, s.w2, src, inv, offsets, tile_e, k, r)
            sh = s.shared(hs).to(y.dtype)
            if torch.is_grad_enabled(): s.load.add_(counts.detach())
            if xres is not None:                    # RESADD: block output = residual + (routed + shared), same graph
                return xres + (y + sh).view(shp), aux
            return (y + sh).view(shp), aux
        idx = torch.topk(scores + s.bias, k, dim=-1).indices
        w = scores.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
        flat = idx.reshape(-1); order = torch.argsort(flat, stable=True)
        counts = torch.histc(flat.float(), bins=E, min=0, max=E-1); ci = counts.to(torch.int64)
        pc = ((ci+M.TILE-1)//M.TILE*M.TILE).clamp(min=M.TILE)
        Mp = N*k+M.TILE*E; pend = pc.cumsum(0); pend[-1:].fill_(Mp); pstart = pend-pc
        e_sorted = flat[order]
        pos = pstart[e_sorted]+torch.arange(N*k, device=h32.device)-(ci.cumsum(0)-ci)[e_sorted]
        src = torch.full((Mp,), N, dtype=torch.int64, device=h32.device).index_copy_(0, pos, order//k)
        inv = torch.empty_like(pos).scatter_(0, order, pos); offsets = pend.to(torch.int32)
        tile_e = M.tile_experts(offsets, Mp)
        wp = torch.zeros(Mp, device=h32.device, dtype=torch.bfloat16).index_copy(
            0, pos, w.reshape(-1)[order].to(torch.bfloat16)).unsqueeze(-1)
        y = OCB.cached_experts(he, wp, s.w13, s.w2, src, inv, offsets, tile_e, k, r)
        y = y+s.shared(hs).to(y.dtype)
        f = counts.detach()*(E/(N*k)); P = (scores/scores.sum(-1, keepdim=True)).mean(0)
        aux = c.aux_alpha*(f*P).sum()
        if torch.is_grad_enabled(): s.load.add_(counts.detach())
        return y.view(shp), aux

    def block_forward(s, x, cos, sin, mask, v1):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        ha, hb, _ = fork2(x2, s.n1.weight)
        a, v1 = (attn_forward3 if ATTN else attn_forward2)(s.attn, ha.view(shp), hb.view(shp), cos, sin, mask, v1)
        a2 = a.reshape(-1, shp[-1])
        if a2.dtype != x2.dtype:
            raise RuntimeError('deepopt_fork: residual stream and attention output dtypes differ')
        if s.is_moe:
            xm, h32, he, hs, _ = addfork3(x2, a2, s.n2.weight)
            if RESADD and ROUTE:
                out, aux = moe_forward3(s.ffn, h32, he, hs, shp, xres=xm.view(shp))
                return out, v1, aux
            f, aux = moe_forward3(s.ffn, h32, he, hs, shp)
        else:
            xm, hd, _ = addfork1(x2, a2, s.n2.weight)
            f, aux = s.ffn(hd.view(shp)), x.new_zeros(())
        return xm.view(shp) + f, v1, aux

    K.Block.forward = block_forward
    return dict(event='deepopt_fork_installed', blocks=len(model.blocks), eps=EPS32, fwd_cfg=[FWD_BR, FWD_WARPS],
                bwd_cfg=[BWD_ROWS, BWD_BR, BWD_WARPS], bwd3_cfg=[BWD3_ROWS, BWD3_BR, BWD3_WARPS], route=ROUTE, rpost=RPOST, attn=ATTN, resadd=RESADD and ROUTE, rlin=RLIN)
