"""Reference attention for KF_ATTN=sdpa and for the FlexAttention parity test: per-document torch SDPA, same semantics as
the FA4 call (causal, local window of mask.window keys, GQA). Slow (a Python loop over documents) but simple and exact."""
import torch
import torch.nn.functional as F


def run_sdpa(q, k, v, mask):
    cu = mask.cu.tolist(); out = torch.empty_like(q); rep = q.shape[1] // k.shape[1]
    for a, b in zip(cu[:-1], cu[1:]):
        if b <= a:
            continue
        qs = q[a:b].transpose(0, 1)[None]; ks = k[a:b].transpose(0, 1).repeat_interleave(rep, 0)[None]
        vs = v[a:b].transpose(0, 1).repeat_interleave(rep, 0)[None]; L = b - a
        if mask.window and mask.window < L:
            i = torch.arange(L, device=q.device)
            o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=(i[None, :] <= i[:, None]) & (i[None, :] > i[:, None] - mask.window))
        else:
            o = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
        out[a:b] = o[0].transpose(0, 1)
    return out
