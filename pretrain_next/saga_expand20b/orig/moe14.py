"""Opt-in fused SwiGLU for the take5_v4 model (enable with install()): same math, fewer memory passes.

MoE experts: silu(a) * b * gate  ->  swiglu14.gated_swiglu(h, gate)   (one kernel each way, gate grad fused in)
MLP (shared expert, dense layer): silu(a) * b  ->  swiglu14.swiglu(h)
Only the BF16 path is replaced; with K.FP8['moe'] on, the original forward runs.
"""
import torch
import torch.nn.functional as F
import keyframe_train_take5_v4 as K
from swiglu14 import gated_swiglu, swiglu

_orig_moe = K.MoE.forward


def mlp_forward(s, x):
    h = K.lin(x, s.w13.weight)
    shp = h.shape
    y = swiglu(h.reshape(-1, shp[-1]).contiguous()).view(*shp[:-1], shp[-1] // 2)
    return K.lin(y, s.w2.weight)


def moe_forward(s, x):
    if K.FP8["moe"] or getattr(K, "ACE_TAU", 0.0):
        return _orig_moe(s, x)
    c, shp = s.c, x.shape
    x = x.reshape(-1, shp[-1])
    N, E, k = x.size(0), c.n_exp, c.top_k
    with torch.autocast("cuda", enabled=False):
        scores = torch.sigmoid(F.linear(x.float(), s.router.float()))
    idx = torch.topk(scores + s.bias, k, dim=-1).indices
    w = scores.gather(-1, idx)
    w = w / w.sum(-1, keepdim=True)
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
    pos = pstart[e_sorted] + torch.arange(N * k, device=x.device) - (ci.cumsum(0) - ci)[e_sorted]
    src = torch.full((Mp,), N, dtype=torch.int64, device=x.device).index_copy_(0, pos, order // k)
    inv_p = torch.empty_like(pos).scatter_(0, order, pos)
    offp = pend.to(torch.int32)
    xp = K._GatherPad.apply(x.bfloat16(), src, inv_p, k)
    wp = torch.zeros(Mp, device=x.device, dtype=torch.bfloat16).index_copy(0, pos, w.reshape(-1)[order].to(torch.bfloat16)).unsqueeze(-1)
    h = torch._grouped_mm(xp, s.w13.bfloat16().transpose(-2, -1), offs=offp)
    o = torch._grouped_mm(gated_swiglu(h.contiguous(), wp), s.w2.bfloat16().transpose(-2, -1), offs=offp)
    y = K._CombinePad.apply(o, inv_p, src, k)
    y = y + s.shared(x.bfloat16()).to(y.dtype)
    f = counts.detach() * (E / (N * k))
    P = (scores / scores.sum(-1, keepdim=True)).mean(0)
    aux = c.aux_alpha * (f * P).sum()
    if torch.is_grad_enabled():
        s.load.add_(counts.detach())
    return y.view(shp), aux


def install(mlp=True, moe=True):
    if moe:
        K.MoE.forward = moe_forward
    if mlp:
        K.MLP.forward = mlp_forward
