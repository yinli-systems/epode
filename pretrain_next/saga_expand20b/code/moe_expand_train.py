"""Training-side view of expansion D for train_text13_expand.py: frozen inherited weights in bf16 buffers (no fp32 master,
no gradient, no optimizer state), trainable new weights as fp32 Parameters (Shadow gives them bf16 working copies).

MoEX (one MoE layer): routed experts = [copy 0 (frozen buffer, 44) ; copies 1..C-1 (trainable Parameter, 88)], concatenated
in the forward into one (132, ...) weight for a single grouped GEMM (moe14's fused gated SwiGLU, same math as production);
the router (132 x d) and the balancing bias are fully trainable / updated. Shared expert = frozen old units + trainable new
units (zero-init W2), computed as two MLPs and summed (= one wider MLP).
install(model, sd, spec) swaps every MoE layer of a Model12 built with the BASE (x24q) cfg, loads x24q into everything,
freezes all inherited tensors and returns the list of new modules.
"""
import torch
import torch.nn.functional as F
from torch import nn
import keyframe_train_take5_v4 as K
from swiglu14 import gated_swiglu, swiglu
import expand_x24q as X


class FrozenMLP(nn.Module):
    """SwiGLU MLP whose weights are bf16 buffers (saved in state_dict, never trained)."""
    def __init__(s, w13, w2):
        super().__init__()
        s.register_buffer('w13', w13.bfloat16().contiguous()); s.register_buffer('w2', w2.bfloat16().contiguous())

    def forward(s, x):
        h = F.linear(x.bfloat16(), s.w13)
        shp = h.shape
        y = swiglu(h.reshape(-1, shp[-1]).contiguous()).view(*shp[:-1], shp[-1] // 2)
        return F.linear(y, s.w2)


class MoEX(nn.Module):
    def __init__(s, c, n_exp, top_k, parts, w13_0, w2_0, shared_old):
        super().__init__()
        s.c, s.E, s.k = c, n_exp, top_k
        s.E0 = w13_0.shape[0]
        s.router = nn.Parameter(parts['router'].clone())                         # (E, d) fp32, AdamW
        s.w13 = nn.Parameter(parts['w13_twins'].clone()); s.w13.ns_split = 2      # (E-E0, 2h, d) fp32, NorMuon
        s.w2 = nn.Parameter(parts['w2_twins'].clone())                             # (E-E0, d, h)
        s.register_buffer('w13_f', w13_0.bfloat16().contiguous())                  # copy 0: frozen original experts
        s.register_buffer('w2_f', w2_0.bfloat16().contiguous())
        s.shared_old = shared_old
        s.shared_new = K.MLP(c.d, parts['ff_new'])
        with torch.no_grad():
            s.shared_new.w13.weight.copy_(parts['sh_w13_new']); s.shared_new.w2.weight.copy_(parts['sh_w2_new'])
        s.register_buffer('bias', parts['bias'].clone(), persistent=True)
        s.register_buffer('load', torch.zeros(n_exp), persistent=False)

    def forward(s, x):                                   # moe14.moe_forward with the concatenated expert weights
        c, shp = s.c, x.shape
        x = x.reshape(-1, shp[-1])
        N, E, k = x.size(0), s.E, s.k
        with torch.autocast('cuda', enabled=False):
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
        W13 = torch.cat([s.w13_f, s.w13.bfloat16()])
        W2 = torch.cat([s.w2_f, s.w2.bfloat16()])
        h = torch._grouped_mm(xp, W13.transpose(-2, -1), offs=offp)
        o = torch._grouped_mm(gated_swiglu(h.contiguous(), wp), W2.transpose(-2, -1), offs=offp)
        y = K._CombinePad.apply(o, inv_p, src, k)
        xb = x.bfloat16()
        y = y + s.shared_old(xb).to(y.dtype) + s.shared_new(xb).to(y.dtype)
        f = counts.detach() * (E / (N * k))
        P = (scores / scores.sum(-1, keepdim=True)).mean(0)
        aux = c.aux_alpha * (f * P).sum()
        if torch.is_grad_enabled():
            s.load.add_(counts.detach())
        return y.view(shp), aux


def install(model, sd, spec):
    """model: Model12 with the x24q cfg, on CPU, weights not yet loaded. Loads x24q, replaces the MoE layers, freezes
    all inherited tensors. Returns the MoEX modules."""
    c = model.c
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or [m for m in missing if not m.endswith('.load')]:
        raise SystemExit(f'x24q does not match: missing {missing[:4]} unexpected {unexpected[:4]}')
    for p in model.parameters():
        p.requires_grad_(False)
    news = []
    ecfg = X.expanded_cfg(spec)
    for i in X.moe_layers():
        b = model.blocks[i]; old = b.ffn; pre = f'blocks.{i}.ffn.'
        parts = X.layer_parts(sd, i, spec)
        shared_old = FrozenMLP(sd[pre + 'shared.w13.weight'], sd[pre + 'shared.w2.weight'])
        m = MoEX(c, ecfg['n_exp'], ecfg['top_k'], parts, sd[pre + 'w13'], sd[pre + 'w2'], shared_old)
        b.ffn = m; news.append(m)
        del old
    return news


def trainable_state(model):
    """The delta file: every trainable tensor (bf16 matrices, fp32 router) + balancing biases, keyed like standard_sd."""
    out = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            out[n] = p.detach().to(torch.bfloat16 if p.dim() >= 2 and not n.endswith('router') else torch.float32).cpu()
    for n, b in model.named_buffers():
        if n.endswith('ffn.bias'):
            out[n] = b.detach().float().cpu()
    return out


@torch.no_grad()
def twin_stats(news, base_e=44):
    """Per layer: cosine(copy1, copy2) and cosine(copy1, copy0) of flattened W13 and W2 (mean over experts); relative RMS
    of copy1-copy2 in W2; RMS of the new shared W2 (starts at 0)."""
    rows = []
    for m in news:
        a13, b13 = m.w13[:base_e].float(), m.w13[base_e:2 * base_e].float()
        a2, b2 = m.w2[:base_e].float(), m.w2[base_e:2 * base_e].float()
        o13, o2 = m.w13_f.float(), m.w2_f.float()
        cos = lambda u, v: F.cosine_similarity(u.flatten(1), v.flatten(1), dim=1).mean().item()
        rows.append(dict(cos12_w13=round(cos(a13, b13), 6), cos10_w13=round(cos(a13, o13), 6), cos12_w2=round(cos(a2, b2), 6),
                         cos10_w2=round(cos(a2, o2), 6), d13=f'{(a13 - b13).pow(2).mean().sqrt().item() / o13.pow(2).mean().sqrt().item():.3e}',
                         sh_new_w2_rms=f'{m.shared_new.w2.weight.float().pow(2).mean().sqrt().item():.3e}',
                         router_cos12=round(F.cosine_similarity(m.router[base_e:2 * base_e], m.router[2 * base_e:], dim=1).mean().item(), 6),
                         router_cos10=round(F.cosine_similarity(m.router[:base_e], m.router[base_e:2 * base_e], dim=1).mean().item(), 6)))
    return rows
