"""Epode (Saga 7B MoE) as an out-of-tree vLLM model (vLLM 0.20, TP=1), for a same-model comparison of our serving engine
(hf/serve_epode.py) with vLLM's scheduler, paged KV cache, attention backend and fused MoE kernels.

Loaded as a vLLM general plugin: a directory on PYTHONPATH holding this file and an epode_vllm-0.1.dist-info with
entry_points.txt `[vllm.general_plugins] epode = epode_vllm:register` (no change to the vLLM environment).
Weights: export_hf.py writes config.json + safetensors with the HF port's parameter names (blocks.i.attn.wqg.weight, ...).

Same math as hf/modeling_epode.py (the reference forward):
  * fp32 residual stream; RMSNorm in fp32 with fp32 epsilon; inputs of every GEMM in bf16
  * embedding (tied with the head) scaled by sqrt(d) (config emb_scale / tie_word_embeddings: Canto 3.3B is untied, unscaled); logits soft-capped 30 * tanh(z / 30) (LogitsProcessor soft_cap)
  * attention: [q; gate] and [k; v] projections, per-head RMSNorm of q and k, RoPE (neox halves, theta 1e5) in fp32,
    value residual v <- lerp(v, v_layer0, lam) from layer 1 on, output * sigmoid(gate); sliding window 1024 on local layers
    (global: every 4th layer and the last); vLLM's window w covers the token and the w - 1 before it, as ours (qp - kp < w)
  * 2 dense SwiGLU layers, then MoE: router logits in fp32, sigmoid scores, top-4 on score + balancing bias, weights =
    chosen scores renormalized (vLLM FusedMoE scoring_func='sigmoid' + e_score_correction_bias, the DeepSeek-V3 rule);
    44 SwiGLU experts (w13 = [gate; up], as vLLM's w13_weight) and one shared expert added outside FusedMoE
Known difference: FusedMoE returns the routed sum in bf16 (ours sums in fp32).
FP8 (vllm serve --quantization fp8): vLLM's online FP8 of every ReplicatedLinear and FusedMoE (weights per-tensor
scaled e4m3, activations quantized dynamically: W8A8); embedding / head, router, norms stay as above. Ours is W8A16
(per-output-row weight scales, bf16 activations), so the matched pair is 'FP8 weights', not the identical scheme."""
from collections.abc import Iterable
import math

import torch
from torch import nn
import torch.nn.functional as F
from transformers import PretrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.sequence import IntermediateTensors

EPS = torch.finfo(torch.float32).eps


class EpodeConfig(PretrainedConfig):
    model_type = 'epode'

    def __init__(self, vocab_size=65536, d=2048, n_layer=24, n_head=16, n_kv=4, head_dim=128, n_dense=2, dense_ff=6144,
                 n_exp=44, moe_top_k=4, exp_ff=1024, shared_ff=2048, seq=4096, window=1024, global_every=4,
                 rope_theta=1e5, rope_theta_global=0.0, softcap=30.0, emb_scale=None, bos_token_id=0, eos_token_id=0, pad_token_id=0, **kw):
        self.vocab_size, self.d, self.n_layer, self.n_head, self.n_kv, self.head_dim = vocab_size, d, n_layer, n_head, n_kv, head_dim
        self.n_dense, self.dense_ff, self.n_exp, self.moe_top_k, self.exp_ff, self.shared_ff = n_dense, dense_ff, n_exp, moe_top_k, exp_ff, shared_ff
        self.seq, self.window, self.global_every = seq, window, global_every
        self.rope_theta, self.rope_theta_global, self.softcap = rope_theta, rope_theta_global, softcap
        self.emb_scale = emb_scale                     # None = sqrt(d) (Saga, Verse); 1.0 = unscaled (Canto 3.3B)
        self.hidden_size, self.num_hidden_layers, self.num_attention_heads, self.num_key_value_heads = d, n_layer, n_head, n_kv
        self.max_position_embeddings = seq
        kw.setdefault('tie_word_embeddings', True)
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id, pad_token_id=pad_token_id, **kw)


def rms(x, w):                                         # x fp32, w fp32
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, pos, inv):                                 # x (N, H, D) fp32, pos (N,)
    f = pos.float()[:, None] * inv                     # (N, D/2)
    cos, sin = f.cos()[:, None], f.sin()[:, None]
    x1, x2 = x.chunk(2, -1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


def fp32_param(*shape):
    return nn.Parameter(torch.ones(*shape, dtype=torch.float32), requires_grad=False)


class EpodeAttn(nn.Module):
    def __init__(self, c, layer, is_global, cache_config, prefix, qc=None):
        super().__init__()
        self.c, hd = c, c.head_dim
        self.wqg = ReplicatedLinear(c.d, 2 * c.n_head * hd, bias=False, quant_config=qc, prefix=f'{prefix}.wqg')
        self.wkv = ReplicatedLinear(c.d, 2 * c.n_kv * hd, bias=False, quant_config=qc, prefix=f'{prefix}.wkv')
        self.wo = ReplicatedLinear(c.n_head * hd, c.d, bias=False, quant_config=qc, prefix=f'{prefix}.wo')
        self.qn, self.kn = fp32_param(hd), fp32_param(hd)
        self.lam = fp32_param(()) if layer > 0 else None
        theta = (c.rope_theta_global or c.rope_theta) if is_global else c.rope_theta
        self.register_buffer('inv', 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)), persistent=False)
        self.attn = Attention(c.n_head, hd, hd ** -0.5, num_kv_heads=c.n_kv, cache_config=cache_config,
                              per_layer_sliding_window=None if is_global else c.window, prefix=f'{prefix}.attn')

    def forward(self, pos, h16, v1):
        c, N, HQ, HK, HD = self.c, h16.size(0), self.c.n_head, self.c.n_kv, self.c.head_dim
        qg, _ = self.wqg(h16)
        kv, _ = self.wkv(h16)
        q, g = qg.split(HQ * HD, -1)
        k, v = kv.split(HK * HD, -1)
        q = rope(rms(q.view(N, HQ, HD).float(), self.qn), pos, self.inv).to(h16.dtype).reshape(N, HQ * HD)
        k = rope(rms(k.view(N, HK, HD).float(), self.kn), pos, self.inv).to(h16.dtype).reshape(N, HK * HD)
        if v1 is None:
            v1 = v
        else:
            v = torch.lerp(v.float(), v1.float(), self.lam).to(h16.dtype)
        y = self.attn(q.contiguous(), k.contiguous(), v.contiguous()) * torch.sigmoid(g)
        out, _ = self.wo(y)
        return out, v1


class EpodeMLP(nn.Module):
    def __init__(self, d, ff, prefix, qc=None):
        super().__init__()
        self.w13 = ReplicatedLinear(d, 2 * ff, bias=False, quant_config=qc, prefix=f'{prefix}.w13')
        self.w2 = ReplicatedLinear(ff, d, bias=False, quant_config=qc, prefix=f'{prefix}.w2')

    def forward(self, h16):
        ab, _ = self.w13(h16)
        a, b = ab.chunk(2, -1)
        out, _ = self.w2(F.silu(a) * b)
        return out


class EpodeMoE(nn.Module):
    def __init__(self, c, prefix, qc=None):
        super().__init__()
        self.router = nn.Parameter(torch.zeros(c.n_exp, c.d, dtype=torch.float32), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(c.n_exp, dtype=torch.float32), requires_grad=False)
        self.experts = FusedMoE(num_experts=c.n_exp, top_k=c.moe_top_k, hidden_size=c.d, intermediate_size=c.exp_ff,
                                renormalize=True, scoring_func='sigmoid', e_score_correction_bias=self.bias,
                                router_logits_dtype=torch.float32, quant_config=qc, prefix=f'{prefix}.experts')
        self.shared = EpodeMLP(c.d, c.shared_ff, f'{prefix}.shared', qc)

    def forward(self, h32, h16):
        logits = F.linear(h32, self.router)
        return self.experts(hidden_states=h16, router_logits=logits).float() + self.shared(h16).float()


class EpodeBlock(nn.Module):
    def __init__(self, c, layer, cache_config, prefix, qc=None):
        super().__init__()
        self.is_global = (layer % c.global_every == c.global_every - 1) or layer == c.n_layer - 1
        self.n1, self.n2 = fp32_param(c.d), fp32_param(c.d)
        self.attn = EpodeAttn(c, layer, self.is_global, cache_config, f'{prefix}.attn', qc)
        self.is_moe = layer >= c.n_dense
        self.ffn = EpodeMoE(c, f'{prefix}.ffn', qc) if self.is_moe else EpodeMLP(c.d, c.dense_ff, f'{prefix}.ffn', qc)

    def forward(self, pos, x, v1):
        a, v1 = self.attn(pos, rms(x, self.n1).to(torch.bfloat16), v1)
        x = x + a.float()
        h = rms(x, self.n2)
        y = self.ffn(h, h.to(torch.bfloat16)) if self.is_moe else self.ffn(h.to(torch.bfloat16)).float()
        return x + y, v1


@support_torch_compile
class EpodeModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ''):
        super().__init__()
        c = vllm_config.model_config.hf_config
        self.c = c
        self.emb = VocabParallelEmbedding(c.vocab_size, c.d)
        self.blocks = nn.ModuleList([EpodeBlock(c, i, vllm_config.cache_config, f'{prefix}.blocks.{i}', vllm_config.quant_config)
                                     for i in range(c.n_layer)])
        self.norm = fp32_param(c.d)

    def embed_input_ids(self, input_ids):
        return self.emb(input_ids)

    def forward(self, input_ids: torch.Tensor | None, positions: torch.Tensor,
                intermediate_tensors: IntermediateTensors | None = None,
                inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        e = inputs_embeds if inputs_embeds is not None else self.emb(input_ids)
        x = e.float() * (getattr(self.c, 'emb_scale', None) or math.sqrt(self.c.d))
        v1 = None
        for b in self.blocks:
            x, v1 = b(positions, x, v1)
        return rms(x, self.norm).to(torch.bfloat16)


class EpodeForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ''):
        super().__init__()
        c = vllm_config.model_config.hf_config
        self.config = c
        self.model = EpodeModel(vllm_config=vllm_config, prefix='model')
        self.lm_head = ParallelLMHead(c.vocab_size, c.d, prefix='lm_head')
        if getattr(c, 'tie_word_embeddings', True):    # Canto 3.3B keeps its own head (checkpoint name head.weight)
            self.lm_head = self.lm_head.tie_weights(self.model.emb)
        self.logits_processor = LogitsProcessor(c.vocab_size, soft_cap=c.softcap)

    def embed_input_ids(self, input_ids):
        return self.model.embed_input_ids(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors: IntermediateTensors | None = None, inputs_embeds=None):
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Checkpoint names are the HF port's (emb.weight, blocks.i.attn.wqg.weight, blocks.i.ffn.w13 (E, 2F, d), ...);
        TP=1. Through each parameter's own weight_loader when it has one (ReplicatedLinear, FusedMoE per expert and shard,
        embedding): with --quantization fp8 those parameters start on the meta device and are quantized as they load."""
        params = dict(self.named_parameters())
        loaded = set()
        tied = getattr(self.config, 'tie_word_embeddings', True)
        for name, t in weights:
            if name == 'head.weight' and not tied:
                p = params['lm_head.weight']
                (getattr(p, 'weight_loader', None) or (lambda q, x: q.data.copy_(x)))(p, t.to(p.dtype)); loaded.add('lm_head.weight'); continue
            n = 'model.' + name
            moe = t.dim() == 3 and ('.ffn.w13' in n or '.ffn.w2' in n)
            n = n.replace('.ffn.w13', '.ffn.experts.w13_weight') if moe and '.ffn.w13' in n else n
            n = n.replace('.ffn.w2', '.ffn.experts.w2_weight') if moe and '.ffn.w2' in n else n
            for a in ('.n1', '.n2', '.attn.qn', '.attn.kn', '.attn.lam', '.ffn.router', '.ffn.bias'):
                if n.endswith(a + '.weight'):
                    n = n[:-len('.weight')]
            if n == 'model.norm.weight':
                n = 'model.norm'
            if n not in params:
                raise KeyError(f'checkpoint tensor {name} -> {n} has no parameter')
            p = params[n]
            wl = getattr(p, 'weight_loader', None)
            if moe:
                F = t.size(1) // 2 if n.endswith('w13_weight') else None
                for e in range(t.size(0)):
                    if F:
                        wl(p, t[e, :F], n, shard_id='w1', expert_id=e)
                        wl(p, t[e, F:], n, shard_id='w3', expert_id=e)
                    else:
                        wl(p, t[e], n, shard_id='w2', expert_id=e)
            elif wl is not None and p.dim() >= 2:
                if tuple(p.shape) != tuple(t.shape):
                    raise ValueError(f'{name}: checkpoint {tuple(t.shape)} vs parameter {tuple(p.shape)}')
                wl(p, t.to(p.dtype))
            else:
                if p.shape != t.shape:
                    raise ValueError(f'{name}: checkpoint {tuple(t.shape)} vs parameter {tuple(p.shape)}')
                p.data.copy_(t.to(p.dtype))
            loaded.add(n)
        missing = [n for n in params if n not in loaded and (tied and not n.startswith('lm_head') or not tied)]
        if missing:
            raise ValueError(f'parameters without checkpoint tensors: {missing[:6]} ({len(missing)})')
        return loaded | {n for n in params if n.startswith('lm_head')}


def register():
    from transformers import AutoConfig
    from vllm import ModelRegistry
    try:
        AutoConfig.register('epode', EpodeConfig)
    except ValueError:                                 # already registered in this process
        pass
    if 'EpodeForCausalLM' not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model('EpodeForCausalLM', 'epode_vllm:EpodeForCausalLM')
