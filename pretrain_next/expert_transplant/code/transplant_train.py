"""Training-side expert transplant for train_text13_transplant.py.

One Saga MoE layer L gets an extra branch next to its own MoE (which stays frozen, routing bias included):

    y = MoE_saga(x) + alpha * W_out . sum_j g_j(u) E_j(u),     u = W_in x + b_in,   x = block.n2 output (Saga's MoE input)

alpha is a trainable scalar initialised to 0, so step 0 is x24q exactly (0 * finite = 0). Trainable: W_in (d x d), b_in, W_out
(d x d), alpha and the gate rows of the transplanted experts. Frozen: every x24q tensor and the transplanted expert weights
(bf16 buffers, no gradient, no optimizer state).

Arm file (build_arms.py): dict(kind, layer, W_in, b_in, W_out, gate=dict(mode, ...), w13 (n, 2h, d) | None, w2 (n, d, h) | None)
  gate mode 'qwen': Qwen's own router over all 128 experts (softmax, top-8, renormalised, norm_topk_prob); rows of the n
                    transplanted experts trainable, the other 120 rows frozen; g_j = renormalised weight of expert j if it is in
                    the top-8, else 0 (i.e. the branch is Qwen's MoE restricted to the transplanted experts, as Qwen routes them)
  gate mode 'saga': Saga's router at layer L over its 44 experts (sigmoid, + balancing bias for selection, top-4, renormalised);
                    the duplicated experts' rows trainable, the others frozen (arm D)
  w13 None        : no experts, the branch is linear: alpha * W_out u (arm C)
Branch outputs are computed densely over the n experts (n <= 8): ~38M MAC / token at n = 8 vs ~1.4G for x24q.
"""
import torch
import torch.nn.functional as F
from torch import nn


class TransplantFFN(nn.Module):
    def __init__(s, saga_moe, arm):
        super().__init__()
        s.saga = saga_moe
        s.kind = arm['kind']
        d = arm['W_in'].shape[1]
        s.W_in = nn.Parameter(arm['W_in'].float().clone())
        s.b_in = nn.Parameter(arm["b_in"].float().clone())
        s.W_out = nn.Parameter(arm['W_out'].float().clone())
        s.alpha = nn.Parameter(torch.zeros(()))
        g = arm['gate']
        s.mode = g['mode'] if arm['w13'] is not None else 'none'
        if arm['w13'] is not None:
            n = arm['w13'].shape[0]
            s.n, s.h = n, arm['w13'].shape[1] // 2
            s.sparse = n > 16                       # many experts (e.g. a whole Qwen MoE layer): grouped GEMM over the top-k only
            if s.sparse:
                s.register_buffer('w13', arm['w13'].bfloat16().contiguous())                         # (n, 2h, d)
                s.register_buffer('w2', arm['w2'].bfloat16().contiguous())                           # (n, d, h)
            else:
                s.register_buffer('w13', arm['w13'].bfloat16().reshape(n * 2 * s.h, d).contiguous())     # rows [e0 a; e0 b; e1 a; ...]
                s.register_buffer('w2', arm['w2'].bfloat16().permute(1, 0, 2).reshape(d, n * s.h).contiguous())
            s.register_buffer('sel', torch.tensor(g['sel'], dtype=torch.long))
            s.register_buffer('rows_all', g['rows_all'].float().clone())         # full router (frozen copy)
            s.gate_router = nn.Parameter(g['rows_all'][g['sel']].float().clone())  # trainable rows of the n experts
            s.top_k = g['top_k']
            if s.mode == 'saga':
                s.register_buffer('sbias', g['bias'].float().clone())
        s.register_buffer('stat', torch.zeros(4 + (s.n if s.mode != 'none' else 0)), persistent=False)

    # Saga's MoE bookkeeping (balancing loop of the trainer) goes to the wrapped MoE
    @property
    def bias(s):
        return s.saga.bias

    @property
    def load(s):
        return s.saga.load

    def gates(s, u):
        """(N, n) branch gate weights from u (fp32 router math, like both models' routers)."""
        rows = s.rows_all.index_copy(0, s.sel, s.gate_router)              # differentiable in gate_router
        with torch.autocast('cuda', enabled=False):
            logits = F.linear(u.float(), rows)
            if s.mode == 'qwen':
                p = F.softmax(logits, -1)
                tv, ti = p.topk(s.top_k, -1)
                denom = tv.sum(-1, keepdim=True)
                ps = p[:, s.sel]
                thr = tv[:, -1:]
                return torch.where(ps >= thr, ps / denom, torch.zeros_like(ps))
            sc = torch.sigmoid(logits)
            ti = torch.topk(sc + s.sbias, s.top_k, -1).indices
            tv = sc.gather(-1, ti)
            denom = tv.sum(-1, keepdim=True)
            chosen = torch.zeros_like(sc, dtype=torch.bool).scatter_(1, ti, True)
            ss = sc[:, s.sel]
            return torch.where(chosen[:, s.sel], ss / denom, torch.zeros_like(ss))

    def branch(s, x):
        """W_out . sum_j g_j E_j(W_in x + b_in) (without alpha); x (N, d)."""
        u = F.linear(x.bfloat16(), s.W_in.bfloat16()) + s.b_in.bfloat16()
        if s.mode == 'none':
            return F.linear(u, s.W_out.bfloat16()), None
        g = s.gates(u)                                                       # (N, n) fp32
        if s.sparse:
            return F.linear(s._sparse_experts(u, g), s.W_out.bfloat16()), g
        h = F.linear(u, s.w13).view(-1, s.n, 2, s.h)
        a = F.silu(h[:, :, 0]) * h[:, :, 1] * g.unsqueeze(-1).to(h.dtype)    # (N, n, h)
        e = F.linear(a.reshape(-1, s.n * s.h), s.w2)                         # (N, d), Qwen-side expert mixture
        return F.linear(e, s.W_out.bfloat16()), g

    def _sparse_experts(s, u, g):
        """sum_j g_j E_j(u) over each token's top-k nonzero gates, with Saga's padded grouped-GEMM dispatch (moe14 / MoEX code)."""
        import keyframe_train_take5_v4 as K
        from swiglu14 import gated_swiglu
        k = min(s.top_k, s.n)
        w, idx = g.topk(k, -1)                                               # gates outside the top-k are 0 anyway
        N, E = u.shape[0], s.n
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.histc(flat.float(), bins=E, min=0, max=E - 1)
        ci = counts.to(torch.int64)
        pc = ((ci + 15) // 16 * 16).clamp(min=16)
        Mp = N * k + 16 * E
        pend = pc.cumsum(0)
        pend[-1:].fill_(Mp)
        pstart = pend - pc
        e_sorted = flat[order]
        pos = pstart[e_sorted] + torch.arange(N * k, device=u.device) - (ci.cumsum(0) - ci)[e_sorted]
        src = torch.full((Mp,), N, dtype=torch.int64, device=u.device).index_copy_(0, pos, order // k)
        inv_p = torch.empty_like(pos).scatter_(0, order, pos)
        offp = pend.to(torch.int32)
        xp = K._GatherPad.apply(u.bfloat16(), src, inv_p, k)
        wp = torch.zeros(Mp, device=u.device, dtype=torch.bfloat16).index_copy(0, pos, w.reshape(-1)[order].to(torch.bfloat16)).unsqueeze(-1)
        h = torch._grouped_mm(xp, s.w13.transpose(-2, -1), offs=offp)
        o = torch._grouped_mm(gated_swiglu(h.contiguous(), wp), s.w2.transpose(-2, -1), offs=offp)
        return K._CombinePad.apply(o, inv_p, src, k)

    def forward(s, x):
        y, aux = s.saga(x)
        shp = x.shape
        b, g = s.branch(x.reshape(-1, shp[-1]))
        out = y + (s.alpha.to(b.dtype) * b).view(y.shape).to(y.dtype)
        if torch.is_grad_enabled():                                          # training forwards: usage statistics
            with torch.no_grad():
                st = [b.float().pow(2).mean(), y.float().pow(2).mean(), torch.ones((), device=x.device), torch.zeros((), device=x.device)]
                if g is not None:
                    st[3] = (g > 0).any(-1).float().mean()
                    st = st + list((g > 0).float().mean(0))
                s.stat.add_(torch.stack(st))
        return out, aux

    @torch.no_grad()
    def report(s):
        """alpha, RMS of alpha*branch relative to Saga's MoE output, token share reaching >= 1 transplanted expert, per-expert hit rate."""
        st = s.stat.clone(); n = float(st[2]) or 1.
        r = dict(alpha=round(float(s.alpha), 5), branch_rel_rms=round(float(abs(float(s.alpha)) * (st[0] / n).sqrt() / ((st[1] / n).sqrt() + 1e-12)), 5),
                 branch_rms_at_alpha1=round(float((st[0] / n).sqrt()), 4), saga_moe_rms=round(float((st[1] / n).sqrt()), 4))
        if s.mode != 'none':
            r['tok_any'] = round(float(st[3] / n), 4)
            hits = [round(float(v / n), 4) for v in st[4:]]
            r['hit'] = hits if len(hits) <= 16 else sorted(hits, reverse=True)[:8]
            r['gate_drift'] = round(float((s.gate_router - s.rows_all[s.sel]).norm() / s.rows_all[s.sel].norm()), 5)
        s.stat.zero_()
        return r


def install(model, arm):
    """Replace blocks[L].ffn by TransplantFFN(Saga MoE, arm). Everything else must already be frozen."""
    import os
    L = arm['layer']
    b = model.blocks[L]
    m = TransplantFFN(b.ffn, arm)
    if os.environ.get('TP_FREEZE_IN'):        # keep the input map at its fitted value: the experts keep seeing Qwen-like inputs
        m.W_in.requires_grad_(False); m.b_in.requires_grad_(False)
    if os.environ.get('TP_FREEZE_GATE') and hasattr(m, 'gate_router'):   # keep the source model's routing rows
        m.gate_router.requires_grad_(False)
    b.ffn = m
    return m


def trainable_state(m):
    """Every branch tensor that can differ from the arm file (frozen-by-option ones included, so eval needs only this + the arm)."""
    return {n: p.detach().float().cpu() for n, p in m.named_parameters() if not n.startswith('saga.')}
