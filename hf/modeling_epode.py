"""Epode MoE language model for Hugging Face transformers (AutoModelForCausalLM with trust_remote_code).

A faithful port of the training model (keyframe_train_take5_v4.Model + kf12_model.Model12), for evaluation
harnesses (OLMES, lm-eval-harness) and release:
  * tied embedding, input scaled by sqrt(d); final RMSNorm; logits soft-capped: cap * tanh(z / cap)
  * attention: fused [q; gate] and [k; v] projections, per-head RMSNorm on q and k before RoPE, GQA, output gated by
    sigmoid(gate); value residual from layer 1 on: v <- lerp(v, v_layer0, lam)
  * sliding-window (local) layers and global layers: global every `global_every`-th layer and the last layer
  * MoE layers after `n_dense` dense layers: sigmoid router (fp32), top-k selection on score + balancing bias, weights =
    selected scores renormalized; SwiGLU experts (E, 2F, d) / (E, d, F); one shared SwiGLU expert
Module and parameter names match the training checkpoints, so weights load without renaming (emb.base.* -> emb.*).
KV cache: transformers DynamicCache (layer 0's values are the value-residual source for every later layer).
"""
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import PretrainedConfig, PreTrainedModel, GenerationMixin
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast


class EpodeConfig(PretrainedConfig):
    model_type = 'epode'

    def __init__(self, vocab_size=65536, d=2048, n_layer=24, n_head=16, n_kv=4, head_dim=128, n_dense=1, dense_ff=6144,
                 n_exp=44, moe_top_k=4, exp_ff=1024, shared_ff=2048, seq=4096, window=1024, global_every=4, rope_theta=1e5,
                 rope_theta_global=0.0, softcap=30.0, bos_token_id=0, eos_token_id=0, pad_token_id=0, **kw):
        self.vocab_size, self.d, self.n_layer, self.n_head, self.n_kv, self.head_dim = vocab_size, d, n_layer, n_head, n_kv, head_dim
        self.n_dense, self.dense_ff, self.n_exp, self.moe_top_k, self.exp_ff, self.shared_ff = n_dense, dense_ff, n_exp, moe_top_k, exp_ff, shared_ff
        self.seq, self.window, self.global_every, self.rope_theta, self.rope_theta_global, self.softcap = seq, window, global_every, rope_theta, rope_theta_global, softcap
        self.hidden_size, self.num_hidden_layers, self.num_attention_heads, self.num_key_value_heads = d, n_layer, n_head, n_kv
        self.max_position_embeddings = seq
        kw.setdefault('tie_word_embeddings', True)
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id, pad_token_id=pad_token_id, **kw)


class RMSNorm(nn.Module):
    """RMSNorm computed in fp32 with fp32 epsilon, as in training and evaluation (fp32 residual stream)."""
    def __init__(s, d):
        super().__init__()
        s.weight = nn.Parameter(torch.ones(d))

    def forward(s, x):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + torch.finfo(torch.float32).eps) * s.weight.float()


def lin(x, w):
    return F.linear(x.to(w.dtype), w)


def _rope(c, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, c.head_dim, 2, device=device).float() / c.head_dim))
    return inv


def apply_rope(x, pos, inv):                       # x (B, T, H, D), pos (B, T)
    f = pos.float()[..., None] * inv                # (B, T, D/2)
    cos, sin = f.cos()[:, :, None], f.sin()[:, :, None]
    x1, x2 = x.float().chunk(2, -1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Attn(nn.Module):
    def __init__(s, c, layer):
        super().__init__()
        s.c, hd = c, c.head_dim
        s.wqg = nn.Linear(c.d, 2 * c.n_head * hd, bias=False)
        s.wkv = nn.Linear(c.d, 2 * c.n_kv * hd, bias=False)
        s.wo = nn.Linear(c.n_head * hd, c.d, bias=False)
        s.qn, s.kn = RMSNorm(hd), RMSNorm(hd)
        s.lam = nn.Parameter(torch.tensor(0.5)) if layer > 0 else None
        s.layer = layer

    def forward(s, x, pos, inv, mask, v1, cache):
        c, B, T = s.c, x.size(0), x.size(1)
        q, g = lin(x, s.wqg.weight).split(c.n_head * c.head_dim, -1)
        k, v = lin(x, s.wkv.weight).split(c.n_kv * c.head_dim, -1)
        q = apply_rope(s.qn(q.view(B, T, c.n_head, -1)), pos, inv)
        k = apply_rope(s.kn(k.view(B, T, c.n_kv, -1)), pos, inv)
        v = v.view(B, T, c.n_kv, -1)
        if v1 is None:
            v1 = v
        else:
            v = torch.lerp(v.float(), v1.float(), s.lam.float())
        q, k, v = (t.transpose(1, 2).to(s.wo.weight.dtype) for t in (q, k, v))
        if cache is not None:
            k, v = cache.update(k, v, s.layer)
        G = c.n_head // c.n_kv
        if GQA_FOLD and G > 1:
            # each KV head's G query heads folded into the query axis (B, n_kv, G*T, D): the memory-efficient kernel takes
            # the boolean mask but not enable_gqa, which falls back to the math kernel with K/V copied G times per call
            qf = q.reshape(B, c.n_kv, G * T, c.head_dim)
            mf = mask.repeat(1, 1, G, 1) if mask is not None and mask.size(-2) == T else mask
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                y = F.scaled_dot_product_attention(qf, k, v, attn_mask=mf).reshape(B, c.n_head, T, c.head_dim)
        else:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):   # cuDNN has no masked kernel on some GPUs (B300)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        y = y.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(g)
        return lin(y, s.wo.weight).float(), v1


class MLP(nn.Module):
    def __init__(s, d, ff):
        super().__init__()
        s.w13 = nn.Linear(d, 2 * ff, bias=False)
        s.w2 = nn.Linear(ff, d, bias=False)

    def forward(s, x):
        a, b = lin(x, s.w13.weight).chunk(2, -1)
        return lin(F.silu(a) * b, s.w2.weight)


# Up to this many (token, expert) pairs per layer the experts run as two batched matmuls over a zero-padded
# (expert, capacity, d) tensor instead of a Python loop of up to 2 x n_exp small GEMMs: generation at batch 64-256 is
# launch-bound in the loop (~0.5 s per decode step on an A40 with all 44 experts in use). Same math and dtypes
# (bf16 GEMM inputs, fp32 combine); results agree with the loop to bf16 rounding (check_moe_bmm). EPODE_MOE_BMM_MAX=0
# turns it off.
MOE_BMM_MAX = int(os.environ.get('EPODE_MOE_BMM_MAX', '16384'))
# grouped-query attention without the enable_gqa fallback (see Attn.forward); EPODE_GQA_FOLD=0 restores enable_gqa
GQA_FOLD = os.environ.get('EPODE_GQA_FOLD', '1') != '0'


class MoE(nn.Module):
    def _experts_bmm(s, xs, es):                       # xs (N, d) grouped by expert, es (N,) sorted expert ids
        E, N = s.c.n_exp, xs.size(0)
        counts = torch.bincount(es, minlength=E)
        rank = torch.arange(N, device=xs.device) - (torch.cumsum(counts, 0) - counts)[es]
        cap = int(counts.max())                        # the layer's only host sync
        xp = xs.new_zeros(E, cap, xs.size(1), dtype=s.w13.dtype)
        xp[es, rank] = xs.to(s.w13.dtype)
        a, b = torch.bmm(xp, s.w13.transpose(1, 2)).chunk(2, -1)
        return torch.bmm(F.silu(a) * b, s.w2.transpose(1, 2))[es, rank].float()

    def __init__(s, c):
        super().__init__()
        s.c = c
        s.router = nn.Parameter(torch.empty(c.n_exp, c.d))
        s.w13 = nn.Parameter(torch.empty(c.n_exp, 2 * c.exp_ff, c.d))
        s.w2 = nn.Parameter(torch.empty(c.n_exp, c.d, c.exp_ff))
        s.shared = MLP(c.d, c.shared_ff)
        s.register_buffer('bias', torch.zeros(c.n_exp), persistent=True)

    def forward(s, x):
        c, shp = s.c, x.shape
        x = x.reshape(-1, shp[-1])
        scores = torch.sigmoid(F.linear(x.float(), s.router.float()))
        idx = torch.topk(scores + s.bias.float(), c.moe_top_k, dim=-1).indices
        w = scores.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
        flat = idx.reshape(-1); wf = w.reshape(-1)
        tok = torch.arange(x.size(0), device=x.device).repeat_interleave(c.moe_top_k)
        order = torch.argsort(flat, stable=True)                  # (token, expert) pairs grouped by expert
        ts, ws = tok[order], wf[order]
        xs = x.to(s.w13.dtype)[ts]                                 # bf16 before the gather: the GEMMs cast to bf16 anyway
        if flat.numel() <= MOE_BMM_MAX:                            # decode / short inputs: all experts in two bmm calls
            out = s._experts_bmm(xs, flat[order])
        else:                                                      # long prefill: one GEMM per expert (big GEMMs anyway)
            counts = torch.bincount(flat, minlength=c.n_exp).tolist() # the layer's only host sync
            out = torch.empty(xs.size(0), shp[-1], device=x.device, dtype=torch.float32); o = 0
            for e, n in enumerate(counts):
                if n:
                    a, b = lin(xs[o:o + n], s.w13[e]).chunk(2, -1)
                    out[o:o + n] = lin(F.silu(a) * b, s.w2[e]).float(); o += n
        y = torch.zeros_like(x, dtype=torch.float32).index_add_(0, ts, out * ws[:, None])
        y = y + s.shared(x).float()
        return y.view(shp)


class Block(nn.Module):
    def __init__(s, c, layer):
        super().__init__()
        s.n1, s.n2 = RMSNorm(c.d), RMSNorm(c.d)
        s.attn = Attn(c, layer)
        s.is_moe = layer >= c.n_dense
        s.ffn = MoE(c) if s.is_moe else MLP(c.d, c.dense_ff)
        s.is_global = (layer % c.global_every == c.global_every - 1) or layer == c.n_layer - 1

    def forward(s, x, pos, inv, mask, v1, cache):
        a, v1 = s.attn(s.n1(x), pos, inv, mask, v1, cache)
        x = x + a
        return x + s.ffn(s.n2(x)), v1


class EpodeForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = EpodeConfig
    _no_split_modules = ['Block']
    _supports_cache_class = True
    _tied_weights_keys = ['head.weight']

    def __init__(s, config):
        super().__init__(config)
        c = config
        s.emb = nn.Embedding(c.vocab_size, c.d)
        s.blocks = nn.ModuleList([Block(c, i) for i in range(c.n_layer)])
        s.norm = RMSNorm(c.d)
        s.head = nn.Linear(c.d, c.vocab_size, bias=False)
        s.head.weight = s.emb.weight
        s.post_init()

    def get_input_embeddings(s):
        return s.emb

    def get_output_embeddings(s):
        return s.head

    def _init_weights(s, m):
        pass                                    # weights always come from a checkpoint

    def _masks(s, attn_2d, B, T, past, device):
        """Boolean SDPA masks (B, 1, T, past+T): causal + padding, and the same with the sliding window."""
        S = past + T
        qp = torch.arange(past, S, device=device)[:, None]; kp = torch.arange(S, device=device)[None, :]
        causal = kp <= qp
        local = causal & (qp - kp < s.config.window)
        pad = attn_2d[:, None, None, :S].bool() if attn_2d is not None else torch.ones(B, 1, 1, S, dtype=torch.bool, device=device)
        g, l = causal[None, None] & pad, local[None, None] & pad
        # a fully masked row (left padding) would give NaN: let it see itself
        diag = (kp == qp)[None, None]
        return g | (diag & ~g.any(-1, keepdim=True)), l | (diag & ~l.any(-1, keepdim=True))

    def forward(s, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, use_cache=None,
                labels=None, cache_position=None, logits_to_keep=0, **kw):
        c = s.config
        B, T = input_ids.shape
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        past = past_key_values.get_seq_length() if past_key_values is not None else 0
        if position_ids is None:
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, past:past + T]
            else:
                position_ids = torch.arange(past, past + T, device=input_ids.device)[None].expand(B, T)
        mg, ml = s._masks(attention_mask, B, T, past, input_ids.device)
        inv = _rope(c, c.rope_theta, input_ids.device)
        inv_g = _rope(c, c.rope_theta_global or c.rope_theta, input_ids.device)
        x = s.emb(input_ids).float() * (c.d ** .5)
        v1 = None
        for b in s.blocks:
            x, v1 = b(x, position_ids, inv_g if b.is_global else inv, mg if b.is_global else ml, v1, past_key_values if use_cache else None)
        x = s.norm(x)
        if logits_to_keep:
            x = x[:, -logits_to_keep:]
        logits = lin(x, s.head.weight).float()
        logits = c.softcap * torch.tanh(logits / c.softcap)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=past_key_values if use_cache else None)


EpodeConfig.register_for_auto_class()
EpodeForCausalLM.register_for_auto_class('AutoModelForCausalLM')
