"""Multi-token prediction (DeepSeek-V3 style, depth 1) for the Epode MoE (Model12).

Training adds one sequential prediction module: for position t it combines the main model's final hidden state h_t
with the embedding of the true next token x_{t+1}, runs one extra transformer block, and predicts x_{t+2} through the
shared (tied) output head:
    h'_t = W [ RMSNorm(h_t) ; RMSNorm(Emb(x_{t+1})) ]        W: (d, 2d)
    logits_t = Head(RMSNorm(Block(h'_t)))                      target x_{t+2}
    loss = loss_main + lam * loss_mtp
The extra block uses the dense layer type (layer index 0 rules), so it adds roughly one layer of compute plus a second
pass through the output head. The module is ignored at inference (it can serve speculative decoding later).
Document boundaries: inputs keep the same document masks, so the MTP block never attends across documents.

usage: model = MTPModel(c, lam=0.3)   # instead of KF.Model12(c); everything else in the trainer stays the same
"""
import torch
import torch.nn as nn
import keyframe_train_take5_v4 as K
import kf12_model as KF
from torch.utils.checkpoint import checkpoint


class MTPModel(KF.Model12):
    def __init__(s, c, lam=0.3):
        super().__init__(c)
        s.lam = lam
        s.mtp_norm_h = nn.RMSNorm(c.d)
        s.mtp_norm_e = nn.RMSNorm(c.d)
        s.mtp_proj = nn.Linear(2 * c.d, c.d, bias=False)
        s.mtp_block = K.Block(c, 0)                 # dense FFN, local-window attention (layer-0 rules)
        s.mtp_norm = nn.RMSNorm(c.d)

    @torch.no_grad()
    def init_weights(s, seed=1234):
        super().init_weights(seed)
        g = torch.Generator().manual_seed(seed + 17)
        s.mtp_proj.weight.copy_(torch.randn(s.mtp_proj.weight.shape, generator=g) * 0.02)
        s.mtp_norm.weight.fill_(.1)                 # same small final gain as the main head (tied embedding)

    def _ce(s, x, t):
        n, loss = x.size(0), 0.0
        if K.PERF["ce_backend"] in ("pregrad", "pregrad_triton") and torch.is_grad_enabled():
            from video_model_perf import linear_ce
            return linear_ce(x, s.head.weight, t, s.c.softcap, K.PERF["ce_chunk"], K.PERF["ce_backend"] == "pregrad_triton"), n
        for i in range(0, n, 4096):
            loss = loss + checkpoint(K.ce_chunk, x[i:i + 4096], s.head.weight, t[i:i + 4096], s.c.softcap, use_reentrant=False)
        return loss, n

    def forward(s, idx, targets, masks, ckpt_layers=0):
        x = s.emb(idx)
        v1, aux = None, 0.0
        for i, b in enumerate(s.blocks):
            m = masks[1] if b.is_global else masks[0]
            if i < ckpt_layers:
                x, v1, a = checkpoint(b, x, *s._rope(b), m, v1, use_reentrant=False)
            else:
                x, v1, a = b(x, *s._rope(b), m, v1)
            aux = aux + a
        main_sum, n = s._ce(s.norm(x).reshape(-1, s.c.d), targets.reshape(-1))
        loss = main_sum / n
        if s.lam and torch.is_grad_enabled():
            B, T = targets.shape
            e = s.emb(targets)                                   # embedding of x_{t+1} at position t
            h = s.mtp_proj(torch.cat([s.mtp_norm_h(x), s.mtp_norm_e(e).to(x.dtype)], -1))
            mb = s.mtp_block
            h, _, a2 = mb(h, *s._rope(mb), masks[1] if mb.is_global else masks[0], None)
            aux = aux + a2
            hm = s.mtp_norm(h)[:, :-1].reshape(-1, s.c.d)          # position t predicts x_{t+2} = targets[t+1]
            tm = targets[:, 1:].reshape(-1)
            mtp_sum, nm = s._ce(hm.contiguous(), tm)
            s.last_mtp = (mtp_sum / nm).detach()
            loss = loss + s.lam * mtp_sum / nm
        return loss, aux
