#!/usr/bin/env python3
"""Non-Invasive Full-Model Installer for Extreme-Throughput B300 Optimizations.

Installs cleanly on top of `deepopt`'s `train_owner_generic.py` (`DEEPOPT_FORK=1`, `DEEPOPT_ROUTE=1`,
`DEEPOPT_BIDIR_COLL=1`, `DEEPOPT_FUSED_TQ=1`, `DEEPOPT_QK`, `DEEPOPT_NS=1`) without modifying any
frozen files on disk.

Controlled via environment flags (all mathematical-precision preserving):
  - `EXTREME_ATTN_CORE=1`: Replaces post-projection attention (`split` + `QK_RMSNorm_RoPE` + `v1 lerp`
    + `FA4` + `out * sigmoid(gate)` + backward `cat`) with `extreme_ops._FusedPostProjAttn`.
  - `EXTREME_ROUTER_POST=1`: Replaces the 11 eager PyTorch router post-processing ops after `DR.route`
    with `extreme_ops.fused_router_post` (wiping out ~5,500 kernel launches/step).
  - `EXTREME_HEAD_CE=1`: Replaces `model.norm(x)` + `linear_ce` with `extreme_ops._FusedFinalNormLinearCE3`
    (fusing final RMSNorm->BF16, accumulating LM-head `dW` straight into `head.weight.grad` with zero
    805 MB per-microbatch `dw` buffer allocation, and L2-subchunking softcap CE).
"""
from __future__ import annotations
import functools
import json
import os
import sys
from types import MethodType
import torch

import extreme_ops as EO


def install_all(model, K, backend, OCB, DQK, ce_fn, global_tokens_per_step: int):
    installed = {}
    use_attn = os.environ.get('EXTREME_ATTN_CORE', '1') == '1'
    use_rpost = os.environ.get('EXTREME_ROUTER_POST', '1') == '1'
    use_head = os.environ.get('EXTREME_HEAD_CE', '1') == '1'
    ce_subchunk = int(os.environ.get('EXTREME_CE_SUBCHUNK', '32768'))

    import deepopt_route as DR
    eps32 = float(torch.finfo(torch.float32).eps)

    if use_attn or use_rpost:
        import deepopt_fork as DF

        def attn_forward_extreme(s, ha, hb, cos, sin, mask, v1):
            c = s.c
            qg = K.lin(ha, s.wqg.weight)
            kv = K.lin(hb, s.wkv.weight)
            eq = eps32 if s.qn.eps is None else float(s.qn.eps)
            y, v1_out = EO.call_fused_post_proj_attn(
                qg, kv, s.qn.weight, s.kn.weight, cos, sin,
                v1, s.lam, mask, eq, c.n_head, c.n_kv, c.head_dim, DQK, backend.run_fa4
            )
            return K.lin(y, s.wo.weight), v1_out

        @torch.compiler.disable
        def _moe_routed_branch(s, scores, sb, he):
            r = s._owner_cache_registry
            r.runtime.load()
            M = r.runtime.M
            c = s.c
            N, E, k = scores.size(0), c.n_exp, c.top_k
            idx, counts, inv, src, offsets = DR.route(sb, k, M.TILE)
            Mp = N * k + M.TILE * E
            tile_e = M.tile_experts(offsets, Mp)
            if use_rpost:
                wp, aux = EO.fused_router_post(scores, idx, inv, counts, Mp, E, k, c.aux_alpha)
            else:
                w = scores.gather(-1, idx)
                w = w / w.sum(-1, keepdim=True)
                wp = torch.zeros(Mp, device=scores.device, dtype=torch.bfloat16).index_copy(
                    0, inv, w.reshape(-1).to(torch.bfloat16)
                ).unsqueeze(-1)
                f = counts.detach() * (E / (N * k))
                P = (scores / scores.sum(-1, keepdim=True)).mean(0)
                aux = c.aux_alpha * (f * P).sum()
            y = OCB.cached_experts(he, wp, s.w13, s.w2, src, inv, offsets, tile_e, k, r)
            if torch.is_grad_enabled():
                s.load.add_(counts.detach())
            return y, aux

        def moe_forward_extreme(s, h32, he, hs, shp):
            with torch.autocast('cuda', enabled=False):
                scores = torch.sigmoid(torch.nn.functional.linear(h32, s.router.float()))
                sb = (scores + s.bias).detach()
            y, aux = _moe_routed_branch(s, scores, sb, he)
            y = y + s.shared(hs).to(y.dtype)
            return y.view(shp), aux

        # Patch Block.forward using deepopt_fork's fork2 / addfork3 / addfork1 + our extreme attn & moe!
        orig_block_fwd = K.Block.forward

        def block_forward_extreme(s, x, cos, sin, mask, v1):
            shp = x.shape
            x2 = x.reshape(-1, shp[-1])
            ha, hb, _ = DF.fork2(x2, s.n1.weight)
            if use_attn:
                a, v1 = attn_forward_extreme(s.attn, ha.view(shp), hb.view(shp), cos, sin, mask, v1)
            else:
                # Fallback to standard QK path
                c, bsz, t = s.attn.c, shp[0], shp[1]
                qwidth, kwid = c.n_head * c.head_dim, c.n_kv * c.head_dim
                q, gate = K.lin(ha.view(shp), s.attn.wqg.weight).split(qwidth, -1)
                key, value = K.lin(hb.view(shp), s.attn.wkv.weight).split(kwid, -1)
                eq = eps32 if s.attn.qn.eps is None else float(s.attn.qn.eps)
                q, key = DQK.qk_norm_rope(q.view(bsz, t, c.n_head, c.head_dim), key.view(bsz, t, c.n_kv, c.head_dim),
                                          s.attn.qn.weight, s.attn.kn.weight, cos, sin, eq, False, False)
                value = value.view(bsz, t, c.n_kv, c.head_dim)
                if v1 is None:
                    v1 = value
                else:
                    value = torch.lerp(value.float(), v1.float(), s.attn.lam)
                out = backend.run_fa4(q.reshape(-1, c.n_head, c.head_dim), key.reshape(-1, c.n_kv, c.head_dim),
                                      value.bfloat16().reshape(-1, c.n_kv, c.head_dim), mask)
                out = out.reshape(bsz, t, -1) * torch.sigmoid(gate)
                a = K.lin(out, s.attn.wo.weight)
            a2 = a.reshape(-1, shp[-1])
            if s.is_moe:
                xm, h32, he, hs, _ = DF.addfork3(x2, a2, s.n2.weight)
                f, aux = moe_forward_extreme(s.ffn, h32, he, hs, shp)
            else:
                xm, hd, _ = DF.addfork1(x2, a2, s.n2.weight)
                f, aux = s.ffn(hd.view(shp)), x.new_zeros(())
            return xm.view(shp) + f, v1, aux

        K.Block.forward = block_forward_extreme
        installed['attn_core'] = use_attn
        installed['router_post'] = use_rpost

    if use_head:
        import video_model_perf as VMP
        EO.HEAD_LOSS_SCALE[0] = 1.0 / float(global_tokens_per_step)
        orig_model_fwd = model.forward

        def model_forward_extreme(s, idx, targets, masks, ckpt_layers=0):
            if not torch.is_grad_enabled() or ckpt_layers > 0:
                return orig_model_fwd(idx, targets, masks, ckpt_layers=ckpt_layers)
            x = s.emb(idx)
            v1, aux = None, 0.0
            for b in s.blocks:
                m = masks[1] if b.is_global else masks[0]
                x, v1, a = b(x, *s._rope(b), m, v1)
                aux = aux + a
            t = targets.reshape(-1)
            loss = EO._FusedFinalNormLinearCE3.apply(
                x, s.norm.weight, s.head.weight, t,
                s.c.softcap, K.PERF['ce_chunk'], ce_subchunk,
                VMP.cached_bf16, ce_fn
            )
            return loss, aux

        model.forward = MethodType(model_forward_extreme, model)
        installed['head_ce_fuse'] = True
        installed['ce_subchunk'] = ce_subchunk
        installed['head_loss_scale'] = EO.HEAD_LOSS_SCALE[0]

    return {'event': 'extreme_ops_installed', **installed}
