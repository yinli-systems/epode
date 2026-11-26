"""MoE layer benchmark on the B300 (pod M, TE 2.21): expert width x implementation path x precision (2026-11-26:
"不是有专门的优化的吗，就是b300底层优化的 ... expert 越宽就越快，你认认真真的测试一下").
Every width keeps the 20.1B-total / 3.1B-active model of fp4_train_bench.py (24 layers, d 2560, shared expert 2560):
  E x ff with E*ff = 102400 and k*ff = 10240 (k/E = 1/10, so rows per expert are the same; only the GEMM width changes).
Implementations of the routed experts:
  old    te.GroupedLinear modules, host-side split list (sync per layer), experts in groups of <=64 (NVFP4 Hadamard limit)
  oldc   same, quantised weights cached across micro-batches (is_first_microbatch=False, i.e. gradient accumulation)
  ops    te.ops.GroupedLinear (graph-safe GroupedTensor path: device-side splits, one cuBLASLt grouped GEMM per op),
         ScaledSwiGLU folds the routing probability into the activation; discrete per-expert weights (SGW=1: one grouped weight)
  fused  te.ops with split_alignment 256 + 32-wide GLU interleave -> CuTe DSL fused grouped MLP (cuDNN FE grouped_gemm_glu_*
         _sm100: FC1 + SwiGLU + prob scale + quantise in one kernel; NVFP4 also fuses the RHT amax)
Timed: forward + backward of one full block (attention, router, permute, experts, unpermute, shared expert), CUDA events,
5 warm-up + 20 timed iterations, grads cleared every iteration. Prints LAYER {json} per width.
NVFP4 in TE 2.21: grouped Hadamard / graph-safe grouped quantise take <=64 tensors per call -> experts split into groups of <=64
(every implementation); the CuTe fused path has no 2D (16x16) weight-scaling grouped quantiser yet -> nvfp4_1d =
NVFP4BlockScaling(disable_2d_quantization=True).
usage: moe_layer_bench.py bf16|fp8|nvfp4|nvfp4_1d old|oldc|ops|fused MICRO [widths e.g. 160x640,80x1280,40x2560,20x5120]"""
import json, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import transformer_engine.pytorch as te
from transformer_engine.common import recipe as R
PREC, IMPL, MICRO = sys.argv[1], sys.argv[2], int(sys.argv[3])
WIDTHS = [tuple(int(v) for v in w.split('x')) for w in (sys.argv[4] if len(sys.argv) > 4 else '160x640,80x1280,40x2560,20x5120').split(',')]
SEQ, D, H, KV, SFF = 4096, 2560, 20, 4, 2560
REC = {'bf16': None, 'fp8': R.MXFP8BlockScaling(), 'nvfp4': R.NVFP4BlockScaling(),
       'nvfp4_1d': R.NVFP4BlockScaling(disable_2d_quantization=True)}[PREC]
ALIGN = 256 if IMPL == 'fused' else 128
dev = 'cuda'; torch.manual_seed(0)


def groups_for(E):
    g = -(-E // 64)
    while E % g: g += 1
    return g


class Block(nn.Module):
    def __init__(s, E, ff):
        super().__init__(); s.E, s.k, s.ff = E, E // 10, ff
        s.attn = te.MultiheadAttention(D, H, num_gqa_groups=KV, attention_dropout=0, attn_mask_type='causal', input_layernorm=True,
                                       normalization='RMSNorm', bias=False, fuse_qkv_params=True, params_dtype=torch.bfloat16, qkv_format='bshd')
        s.ln = te.RMSNorm(D, params_dtype=torch.bfloat16); s.router = nn.Linear(D, E, bias=False, dtype=torch.bfloat16)
        s.shared = te.LayerNormMLP(D, SFF, normalization='RMSNorm', activation='swiglu', bias=False, params_dtype=torch.bfloat16)
        if IMPL in ('old', 'oldc'):
            s.G = groups_for(E); s.eg = E // s.G
            s.fc1 = nn.ModuleList([te.GroupedLinear(s.eg, D, 2 * ff, bias=False, params_dtype=torch.bfloat16) for _ in range(s.G)])
            s.fc2 = nn.ModuleList([te.GroupedLinear(s.eg, ff, D, bias=False, params_dtype=torch.bfloat16) for _ in range(s.G)])
        else:
            kw = dict(bias=False, device=dev, dtype=torch.bfloat16, split_alignment=ALIGN, single_grouped_weight=os.environ.get('SGW', '0') == '1')   # NVFP4 has no grouped non-RHT weight quantiser yet
            s.G = groups_for(E) if PREC != 'bf16' else 1; s.eg = E // s.G        # MXFP8/NVFP4 grouped quantise: <=64 tensors
            s.mlps = nn.ModuleList([te.ops.Sequential(te.ops.GroupedLinear(s.eg, D, 2 * ff, **kw),
                                                      te.ops.ScaledSwiGLU(glu_interleave_size=32 if IMPL == 'fused' else None),
                                                      te.ops.GroupedLinear(s.eg, ff, D, **kw)) for _ in range(s.G)])

    def forward(s, x, fm=None):
        x = x + s.attn(x, is_first_microbatch=fm)
        b, t, d = x.shape; y = s.ln(x).reshape(-1, d)
        logits = s.router(y).float(); p, idx = torch.topk(logits.softmax(-1), s.k, dim=-1)
        mask = torch.zeros_like(logits, dtype=torch.int32).scatter_(1, idx, 1)
        probs = torch.zeros_like(logits).scatter_(1, idx, p)
        pm, pp, rmap, pad_off, tpe_pad = te.moe_permute_and_pad_with_probs(y, probs, mask, mask.sum(0), ALIGN)
        if IMPL in ('old', 'oldc'):
            sp = tpe_pad.tolist(); outs = []; pos = 0
            for gi in range(s.G):
                spg = sp[gi * s.eg:(gi + 1) * s.eg]; n = sum(spg); xg = pm[pos:pos + n]; pos += n
                zg = s.fc1[gi](xg, spg, is_first_microbatch=fm); g, u = zg.chunk(2, -1)
                outs.append(s.fc2[gi](F.silu(g) * u, spg, is_first_microbatch=fm))
            z = (outs[0] if s.G == 1 else torch.cat(outs)) * pp.unsqueeze(-1).to(outs[0].dtype)
        else:
            sz = tpe_pad.to(torch.int64); pq = pp.to(torch.float32)
            if s.G == 1: z = s.mlps[0](pm, sz, pq, sz)
            else:
                bnd = sz.view(s.G, s.eg).sum(1).tolist(); outs = []; pos = 0
                for gi in range(s.G):
                    n = bnd[gi]; szg = sz[gi * s.eg:(gi + 1) * s.eg]
                    outs.append(s.mlps[gi](pm[pos:pos + n], szg, pq[pos:pos + n], szg)); pos += n
                z = torch.cat(outs)
        out = te.moe_unpermute(z, rmap, restore_shape=y.shape, map_type='mask', pad_offsets=pad_off).reshape(b, t, d)
        return x + out + s.shared(x, is_first_microbatch=fm)


def bench(E, ff):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    blk = Block(E, ff).to(dev); nparam = sum(p.numel() for p in blk.parameters())
    x = torch.randn(MICRO, SEQ, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    gout = torch.randn(MICRO, SEQ, D, device=dev, dtype=torch.bfloat16)

    def it(i):
        fm = (i == 0) if IMPL == 'oldc' else None
        if REC is None: out = blk(x, fm)
        else:
            with te.fp8_autocast(enabled=True, fp8_recipe=REC): out = blk(x, fm)
        out.backward(gout)
        x.grad = None
        if IMPL != 'oldc':
            for p in blk.parameters(): p.grad = None
    t0 = time.time()
    for i in range(5): it(i)
    torch.cuda.synchronize(); warm = time.time() - t0
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); n = 20
    a.record()
    for i in range(n): it(i + 5)
    b.record(); torch.cuda.synchronize(); ms = a.elapsed_time(b) / n
    toks = MICRO * SEQ
    r = dict(prec=PREC, impl=IMPL, micro=MICRO, E=E, k=E // 10, ff=ff, layer_params=nparam, rows_per_expert=round(toks * (E // 10) / E),
             layer_ms=round(ms, 3), us_per_ktok=round(ms * 1000 / (toks / 1000), 2), mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
             warm_s=round(warm, 1))
    print('LAYER', json.dumps(r), flush=True)
    del blk, x, gout


for E, ff in WIDTHS:
    try: bench(E, ff)
    except Exception as e:
        print('LAYERFAIL', json.dumps(dict(prec=PREC, impl=IMPL, micro=MICRO, E=E, ff=ff, err=f'{type(e).__name__}: {str(e)[:300]}')), flush=True)
        torch.cuda.empty_cache()
