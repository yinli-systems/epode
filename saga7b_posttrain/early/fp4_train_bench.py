"""Measured single-GPU training throughput on the B300 (pod M) for BF16 / FP8 (MXFP8) / NVFP4 with Transformer Engine 2.21
(2026-11-26.
Full training steps on synthetic tokens: forward, backward, fused AdamW; tokens/s from 10 timed steps after 3 warm-up steps.
  dense  : d 4096, 32 layers, 32 heads (GQA 8 KV), SwiGLU 13312, vocab 65536, seq 4096  -> 7.1B parameters
  moe    : d 2560, 24 layers, 20 heads (GQA 4 KV), 80 experts top-8 (expert SwiGLU 1280) + 1 shared expert (2560), vocab 65536
           -> 20.1B total / 3.1B active. Measured with NL layers (memory: full 20B AdamW does not fit one GPU) and two depths so the
           per-layer cost is exact; the full-depth step time is extrapolated linearly (per layer + embedding/head).
usage: fp4_train_bench.py dense|moe bf16|fp8|nvfp4 [NL] [MICRO]   prints BENCH {json}"""
import json, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import transformer_engine.pytorch as te
from transformer_engine.common import recipe as R
KIND, PREC = sys.argv[1], sys.argv[2]
NL = int(sys.argv[3]) if len(sys.argv) > 3 else (32 if KIND == 'dense' else 12)
MICRO = int(sys.argv[4]) if len(sys.argv) > 4 else 4
SEQ, V = 4096, 65536
ALIGN = int(os.environ.get('ALIGN', 128))
torch.manual_seed(0); dev = 'cuda'
REC = {'bf16': None, 'fp8': R.MXFP8BlockScaling(), 'nvfp4': R.NVFP4BlockScaling()}[PREC]


class Dense(nn.Module):
    def __init__(s, d=4096, L=32, h=32, kv=8, ff=13312):
        super().__init__(); s.emb = nn.Embedding(V, d)
        s.layers = nn.ModuleList([te.TransformerLayer(d, ff, h, num_gqa_groups=kv, hidden_dropout=0, attention_dropout=0, self_attn_mask_type='causal',
                                                      normalization='RMSNorm', activation='swiglu', bias=False, fuse_qkv_params=True,
                                                      params_dtype=torch.bfloat16, attn_input_format='bshd') for _ in range(L)])
        s.norm = te.RMSNorm(d, params_dtype=torch.bfloat16); s.head = te.Linear(d, V, bias=False, params_dtype=torch.bfloat16)

    def forward(s, x):
        h = s.emb(x)
        for l in s.layers: h = l(h)
        return s.head(s.norm(h))


class MoEBlock(nn.Module):
    def __init__(s, d=2560, h=20, kv=4, E=80, k=8, ff=1280, sff=2560):
        super().__init__(); s.E, s.k = E, k
        s.attn = te.MultiheadAttention(d, h, num_gqa_groups=kv, attention_dropout=0, attn_mask_type='causal', input_layernorm=True,
                                       normalization='RMSNorm', bias=False, fuse_qkv_params=True, params_dtype=torch.bfloat16, qkv_format='bshd')
        s.ln = te.RMSNorm(d, params_dtype=torch.bfloat16); s.router = nn.Linear(d, E, bias=False, dtype=torch.bfloat16)
        # TE 2.21 NVFP4 grouped Hadamard kernel takes at most 64 tensors per call -> experts in G equal groups (same math)
        s.G = -(-E // 64); s.eg = E // s.G
        s.fc1 = nn.ModuleList([te.GroupedLinear(s.eg, d, 2 * ff, bias=False, params_dtype=torch.bfloat16) for _ in range(s.G)])
        s.fc2 = nn.ModuleList([te.GroupedLinear(s.eg, ff, d, bias=False, params_dtype=torch.bfloat16) for _ in range(s.G)])
        s.shared = te.LayerNormMLP(d, sff, normalization='RMSNorm', activation='swiglu', bias=False, params_dtype=torch.bfloat16)

    def forward(s, x):
        x = x + s.attn(x)
        b, t, d = x.shape; y = s.ln(x).reshape(-1, d)
        logits = s.router(y).float(); p, idx = torch.topk(logits.softmax(-1), s.k, dim=-1)
        mask = torch.zeros_like(logits, dtype=torch.int32).scatter_(1, idx, 1)
        probs = torch.zeros_like(logits).scatter_(1, idx, p)
        tpe = mask.sum(0)
        # TE 2.21 Megatron path: permute + pad every expert's rows to ALIGN (needed by the FP8/FP4 grouped GEMMs; same for bf16)
        pm, pp, rmap, pad_off, tpe_pad = te.moe_permute_and_pad_with_probs(y, probs, mask, tpe, ALIGN)
        sp = tpe_pad.tolist(); outs = []; pos = 0
        for gi in range(s.G):
            spg = sp[gi * s.eg:(gi + 1) * s.eg]; n = sum(spg); xg = pm[pos:pos + n]; pos += n
            zg = s.fc1[gi](xg, spg); g, u = zg.chunk(2, -1); outs.append(s.fc2[gi](F.silu(g) * u, spg))
        z = (outs[0] if s.G == 1 else torch.cat(outs)) * pp.unsqueeze(-1).to(outs[0].dtype)
        out = te.moe_unpermute(z, rmap, restore_shape=y.shape, map_type='mask', pad_offsets=pad_off).reshape(b, t, d)
        return x + out + s.shared(x)


class MoE(nn.Module):
    def __init__(s, L):
        super().__init__(); d = 2560; s.emb = nn.Embedding(V, d); s.layers = nn.ModuleList([MoEBlock() for _ in range(L)])
        s.norm = te.RMSNorm(d, params_dtype=torch.bfloat16); s.head = te.Linear(d, V, bias=False, params_dtype=torch.bfloat16)

    def forward(s, x):
        h = s.emb(x)
        for l in s.layers: h = l(h)
        return s.head(s.norm(h))


m = (Dense(L=NL) if KIND == 'dense' else MoE(NL)).to(dev); m.emb.to(torch.bfloat16)
nparam = sum(p.numel() for p in m.parameters())
opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
x = torch.randint(0, V, (MICRO, SEQ), device=dev); y = torch.randint(0, V, (MICRO, SEQ), device=dev)


def step():
    if REC is None: out = m(x)
    else:
        with te.fp8_autocast(enabled=True, fp8_recipe=REC): out = m(x)
    loss = F.cross_entropy(out.float().view(-1, V), y.view(-1)); loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    return loss


for _ in range(3): step()
torch.cuda.synchronize(); t0 = time.time(); n = 10
for _ in range(n): step()
torch.cuda.synchronize(); dt = (time.time() - t0) / n
res = dict(kind=KIND, prec=PREC, layers=NL, micro=MICRO, seq=SEQ, params=nparam, step_s=round(dt, 4), tok_s=round(MICRO * SEQ / dt),
           mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
print('BENCH', json.dumps(res), flush=True)
