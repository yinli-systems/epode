"""Architecture candidates for the Epode MoE (proxy A/B before anything goes into the 7B run).

KF_ARCH=gdn   Gated DeltaNet hybrid (Qwen3-Next / Kimi Linear layout): every local sliding-window attention layer becomes
              a Gated DeltaNet layer (fla.layers.gated_deltanet: short conv, alpha/beta gates, output gate + norm);
              the global full-attention layers (every global_every-th and the last) stay as they are, with RoPE and
              value residual. Document boundaries are the same cu_seqlens the attention masks carry. expand_v=1,
              head_dim 128, n_head heads: about +40% parameters in those layers (+9% active overall); the recurrence
              itself is cheap.
KF_ARCH=mhc   Manifold-constrained hyper-connections (DeepSeek, arXiv 2512.24880), n=KF_HC_N (default 4) residual
              streams. Every sublayer (attention, FFN) reads h = H_pre X, writes X <- H_res X + H_post f(norm(h)),
              with H_pre, H_post >= 0 (sigmoid) and H_res doubly stochastic (Sinkhorn-Knopp, 20 iterations), each the sum
              of a static per-layer parameter and a dynamic part from the (normalized) streams. Static init: H_res = I,
              H_pre = e_{layer mod n}, H_post = 1; dynamic part zero-initialized. Output = mean of the streams.
KF_ARCH=gdn+mhc  both.
Everything else (MoE, Muon, DiLoCo, checkpoints) is untouched: the models are Model12 subclasses with the same
parameter naming for the shared parts.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import keyframe_train_take5_v4 as K
import kf12_model as KF


# ------------------------------------------------------------------------------------------------ Gated DeltaNet hybrid
class GDNBlock(K.Block):
    """K.Block whose attention is a Gated DeltaNet layer on local (non-global) layers."""
    def __init__(s, c, layer):
        super().__init__(c, layer)
        s.is_gdn = not s.is_global
        if s.is_gdn:
            from fla.layers.gated_deltanet import GatedDeltaNet
            del s.attn
            s.attn = GatedDeltaNet(hidden_size=c.d, expand_v=1, head_dim=c.head_dim, num_heads=c.n_head, use_gate=True,
                                   use_short_conv=True, conv_size=4, layer_idx=layer)
            for n, p in s.attn.named_parameters():
                if p.dim() != 2 or n.startswith('conv'):          # conv taps, A_log, dt_bias, norm: AdamW, not Muon
                    p.adamw = True

    def forward(s, x, cos, sin, mask, v1):
        if not s.is_gdn:
            return super().forward(x, cos, sin, mask, v1)
        B, T, d = x.shape
        a = s.attn(s.n1(x).reshape(1, B * T, d), cu_seqlens=mask.cu)[0].reshape(B, T, d)
        x = x + a.to(x.dtype)
        if s.is_moe:
            f, aux = s.ffn(s.n2(x))
        else:
            f, aux = s.ffn(s.n2(x)), x.new_zeros(())
        return x + f, v1, aux


# ------------------------------------------------------------------------------------------------ hyper-connections
def sinkhorn(logits, iters=20):
    """(..., n, n) logits -> doubly stochastic matrix (Sinkhorn-Knopp on exp)."""
    M = (logits - logits.amax((-1, -2), keepdim=True)).exp()
    for _ in range(iters):
        M = M / M.sum(-1, keepdim=True)
        M = M / M.sum(-2, keepdim=True)
    return M


class HC(nn.Module):
    """One manifold-constrained hyper-connection around one sublayer f."""
    def __init__(s, d, n, layer):
        super().__init__()
        s.n, s.d = n, d
        s.res = nn.Parameter(torch.zeros(n * n)); s.pre = nn.Parameter(torch.zeros(n)); s.post = nn.Parameter(torch.zeros(n))
        s.dyn = nn.Parameter(torch.zeros(n * n + 2 * n, n, d)); s.dyn.zero_init = True; s.dyn.adamw = True
        s.layer = layer
        s.reset()

    @torch.no_grad()
    def reset(s):
        n = s.n
        s.res.copy_((torch.eye(n) * 8 - 4).reshape(-1))                        # Sinkhorn(exp) ~ identity
        s.pre.fill_(-4.); s.pre[s.layer % n] = 4.                               # read one stream
        s.post.fill_(4.)                                                        # write to every stream
        s.dyn.zero_()

    def maps(s, X):
        """X (B,T,n,d) -> H_pre (B,T,n), H_res (B,T,n,n), H_post (B,T,n); the dynamic part sees RMS-normalized streams."""
        B, T, n, d = X.shape
        inv = torch.rsqrt(X.float().pow(2).mean((-2, -1), keepdim=False) + 1e-6)                # (B,T): joint RMS
        z = torch.einsum('btnd,ond->bto', X, s.dyn.to(X.dtype)).float() * inv.unsqueeze(-1)   # linear(norm(x)) = linear(x)/rms
        res, pre, post = z.split([n * n, n, n], -1)
        return torch.sigmoid(pre + s.pre), sinkhorn((res + s.res).view(B, T, n, n)), torch.sigmoid(post + s.post)

    def read(s, X, H_pre):
        return torch.einsum('btn,btnd->btd', H_pre.to(X.dtype), X)

    def write(s, X, H_res, H_post, y):
        return torch.einsum('btij,btjd->btid', H_res.to(X.dtype), X) + H_post.to(X.dtype).unsqueeze(-1) * y.to(X.dtype).unsqueeze(-2)


class MHCBlock(nn.Module):
    """A K.Block (or GDNBlock) with a hyper-connection around each of its two sublayers. Streams X: (B,T,n,d)."""
    def __init__(s, c, layer, inner):
        super().__init__()
        s.inner = inner                                                         # keeps parameter names blocks.i.inner.*
        s.hc1, s.hc2 = HC(c.d, c.hc_n, 2 * layer), HC(c.d, c.hc_n, 2 * layer + 1)
        s.is_global, s.is_moe = inner.is_global, inner.is_moe

    # the trainer reaches into blocks (norm init, MoE list, compile): expose the wrapped block's parts
    n1 = property(lambda s: s.inner.n1)
    n2 = property(lambda s: s.inner.n2)
    ffn = property(lambda s: s.inner.ffn)
    attn = property(lambda s: s.inner.attn)

    def forward(s, X, cos, sin, mask, v1):
        b = s.inner
        H_pre, H_res, H_post = s.hc1.maps(X)
        h = s.hc1.read(X, H_pre)
        if getattr(b, 'is_gdn', False):
            B, T, d = h.shape
            a = b.attn(b.n1(h).reshape(1, B * T, d), cu_seqlens=mask.cu)[0].reshape(B, T, d)
        else:
            a, v1 = b.attn(b.n1(h), cos, sin, mask, v1)
        X = s.hc1.write(X, H_res, H_post, a)
        H_pre, H_res, H_post = s.hc2.maps(X)
        h = s.hc2.read(X, H_pre)
        if b.is_moe:
            f, aux = b.ffn(b.n2(h))
        else:
            f, aux = b.ffn(b.n2(h)), h.new_zeros(())
        return s.hc2.write(X, H_res, H_post, f), v1, aux


class ArchModel(KF.Model12):
    def __init__(s, c, arch):
        s.arch = set(arch.split('+'))
        super().__init__(c)
        blk = GDNBlock if 'gdn' in s.arch else K.Block
        s.blocks = nn.ModuleList([blk(c, i) for i in range(c.n_layer)])
        if 'mhc' in s.arch:
            c.hc_n = int(os.environ.get('KF_HC_N', '4'))
            s.blocks = nn.ModuleList([MHCBlock(c, i, b) for i, b in enumerate(s.blocks)])

    @torch.no_grad()
    def init_weights(s, seed=1234):
        super().init_weights(seed)
        for m in s.modules():
            if isinstance(m, HC):
                m.reset()
        if 'gdn' in s.arch:                        # fla's own init for its layers (K.Model's randn*0.02 would hit A_log etc.)
            from fla.layers.gated_deltanet import GatedDeltaNet
            g = torch.Generator().manual_seed(seed + 31)
            for m in s.modules():
                if isinstance(m, GatedDeltaNet):
                    for n, p in m.named_parameters():
                        if p.dim() == 2 and not n.startswith('conv'):
                            p.copy_(torch.randn(p.shape, generator=g) * 0.02)
                    m.o_proj.weight.zero_()

    def _run(s, idx, masks, ckpt_layers=0):
        x = s.emb(idx)
        mhc = 'mhc' in s.arch
        if mhc:
            x = x.unsqueeze(-2).expand(-1, -1, s.c.hc_n, -1).contiguous()
        v1, aux = None, 0.0
        for i, b in enumerate(s.blocks):
            m = masks[1] if b.is_global else masks[0]
            if i < ckpt_layers:
                x, v1, a = checkpoint(b, x, *s._rope(b), m, v1, use_reentrant=False)
            else:
                x, v1, a = b(x, *s._rope(b), m, v1)
            aux = aux + a
        if mhc:
            x = x.mean(-2)
        return s.norm(x), aux

    def hidden(s, idx, masks):
        return s._run(idx, masks)[0]

    def forward(s, idx, targets, masks, ckpt_layers=0):
        x, aux = s._run(idx, masks, ckpt_layers)
        x = x.reshape(-1, s.c.d); t = targets.reshape(-1)
        loss, n = 0.0, x.size(0)
        if K.PERF["ce_backend"] in ("pregrad", "pregrad_triton") and torch.is_grad_enabled():
            from video_model_perf import linear_ce
            return linear_ce(x, s.head.weight, t, s.c.softcap, K.PERF["ce_chunk"], K.PERF["ce_backend"] == "pregrad_triton") / n, aux
        for i in range(0, n, 4096):
            loss = loss + checkpoint(K.ce_chunk, x[i:i + 4096], s.head.weight, t[i:i + 4096], s.c.softcap, use_reentrant=False)
        return loss / n, aux


def build(c, arch):
    return ArchModel(c, arch)
