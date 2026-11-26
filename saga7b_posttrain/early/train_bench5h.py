"""Full-model training benchmark + Nsight Systems capture on the B300 (pod M, TE 2.21), 2026-11-26.
.
Models (same as fp4_train_bench*.py):
  dense : d 4096, 32 layers, 32 heads (GQA 8), SwiGLU 13312, vocab 65536 -> 7.11B
  moe   : d 2560, 24 layers, 20 heads (GQA 4), E experts top-E/10, expert SwiGLU FF, shared expert 2560 -> 20.1B / 3.1B active
          (E*FF = 102400; fastest width of the moe_layer_bench sweep: E 20, FF 5120); routed experts on te.ops GroupedLinear
          (graph-safe GroupedTensor path, device-side splits, cuBLASLt grouped GEMM), experts in groups of <=64 for MXFP8/NVFP4.
Step = ACC micro-batches (quantised weights cached via is_first_microbatch on te modules) + one fused AdamW.
env: ACC (micro-batches per step, default 4), CE torch|te (te = fused Triton parallel_cross_entropy on bf16 logits),
     FP8DPA 1 (recipe fp8_dpa: FP8 attention), ROUTER torch|te (te = fused_topk_with_score_function), E, FF,
     LAYOUT bshd|sbhd (sbhd = TE-native sequence-first layout: fused QKV goes to cuDNN without the bshd split copies),
     MAINGRAD 1 (Megatron-style mixed precision: TE wgrad GEMMs accumulate straight into fp32 param.main_grad
       (fuse_wgrad_accumulation / accumulate_into_main_grad: no grad += kernels across micro-batches), fp32 master weights +
       fp32 AdamW states, bf16 copy written back after the step; 18 B/param instead of the 8 B/param bf16 baseline),
     QPARAMS 1 (needs MAINGRAD: te.quantized_model_init -> weights live as NVFP4/MXFP8 tensors, re-quantised once per optimizer
       step from the fp32 master instead of every micro-batch; te.ops GroupedLinear does not cache quantised weights itself),
     SHAREDLN 1 (MoE: the shared expert's LayerNormMLP returns its RMSNorm output, reused for router + experts: one norm less),
     EVALMODE 1 (module.eval(): with dropout 0 this is the same math, and TE skips the train-mode dropout copies),
     QKVFUSE 0 (dense: separate Q/K/V weights; with GQA the fused-QKV split costs .contiguous() copies + a cat in backward),
     QPARAMS without MAINGRAD: bf16 grads in p.grad, cast into the fp32 master once per step,
     GCOFF 1 (gc.freeze + gc.disable after warm-up: no Python GC pauses in the CPU-bound MoE step; Megatron --manual-gc),
     CAP c (MoE drop-and-pad routing with a fixed capacity C = ceil(c*N*k/E/128)*128 per expert: every shape is static, so no
       .item() host sync per layer (moe_permute_and_pad needs one) - Megatron --moe-expert-capacity-factor + pad-to-capacity),
     NORHT 1 (dense, ceiling only: NVFP4 without random Hadamard transform - hurts convergence, not a recipe),
     LASTBF16 n (dense: last n layers outside the FP4 autocast, the NVFP4 paper's accuracy recipe; measures its cost),
     TPROF 1 (torch.profiler over one step: top CUDA ops with Python call stacks -> where copies / adds come from),
     PROF 1 (cudaProfilerStart/Stop around the timed steps + NVTX ranges fwd/bwd/opt, for nsys --capture-range=cudaProfilerApi)
bench5h: CAP routing rewritten (sort-based ranks, spare rows, index_copy/index_select).
usage: train_bench5.py dense|moe bf16|fp8|nvfp4 NL MICRO      prints BENCH {json}"""
import json, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import transformer_engine.pytorch as te
from transformer_engine.common import recipe as R
KIND, PREC, NL, MICRO = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
ACC = int(os.environ.get('ACC', 4)); CE = os.environ.get('CE', 'torch'); ROUTER = os.environ.get('ROUTER', 'torch')
FP8DPA = os.environ.get('FP8DPA', '0') == '1'; MAINGRAD = os.environ.get('MAINGRAD', '0') == '1'; QPARAMS = os.environ.get('QPARAMS', '0') == '1'; SHAREDLN = os.environ.get('SHAREDLN', '0') == '1'; EVALMODE = os.environ.get('EVALMODE', '0') == '1'; TPROF = os.environ.get('TPROF', '0') == '1'; QKVFUSE = os.environ.get('QKVFUSE', '1') == '1'; GCOFF = os.environ.get('GCOFF', '0') == '1'; CAP = float(os.environ.get('CAP', 0));
NORHT = os.environ.get('NORHT', '0') == '1'; LASTBF16 = int(os.environ.get('LASTBF16', 0)); PROF = os.environ.get('PROF', '0') == '1'
LAYOUT = os.environ.get('LAYOUT', 'bshd'); E = int(os.environ.get('E', 20)); FF = int(os.environ.get('FF', 5120))
SEQ, V = 4096, 65536; dev = 'cuda'; torch.manual_seed(0)
kw = dict(fp8_dpa=True) if FP8DPA else {}
if NORHT: kw['disable_rht'] = True
REC = {'bf16': None, 'fp8': lambda: R.MXFP8BlockScaling(**kw), 'nvfp4': lambda: R.NVFP4BlockScaling(**kw)}[PREC]
REC = REC() if REC else None
nv = torch.cuda.nvtx


class Dense(nn.Module):
    def __init__(s, d=4096, L=32, h=32, kv=8, ff=13312):
        super().__init__(); s.emb = nn.Embedding(V, d, dtype=torch.bfloat16)
        s.layers = nn.ModuleList([te.TransformerLayer(d, ff, h, num_gqa_groups=kv, hidden_dropout=0, attention_dropout=0, self_attn_mask_type='causal',
                                                      normalization='RMSNorm', activation='swiglu', bias=False, fuse_qkv_params=QKVFUSE,
                                                      params_dtype=torch.bfloat16, attn_input_format=LAYOUT, fuse_wgrad_accumulation=MAINGRAD) for _ in range(L)])
        s.norm = te.RMSNorm(d, params_dtype=torch.bfloat16); s.head = te.Linear(d, V, bias=False, params_dtype=torch.bfloat16, fuse_wgrad_accumulation=MAINGRAD)

    def forward(s, x, fm=None):
        h = s.emb(x.t() if LAYOUT == 'sbhd' else x); nl = len(s.layers)
        for i, l in enumerate(s.layers):
            if i >= nl - LASTBF16:
                with te.fp8_autocast(enabled=False): h = l(h, is_first_microbatch=fm)
            else: h = l(h, is_first_microbatch=fm)
        return s.head(s.norm(h), is_first_microbatch=fm)


def groups_for(n):
    g = -(-n // 64)
    while n % g: g += 1
    return g


class MoEBlock(nn.Module):
    def __init__(s, d=2560, h=20, kv=4, sff=2560):
        super().__init__(); s.k = max(1, E // 10)
        s.attn = te.MultiheadAttention(d, h, num_gqa_groups=kv, attention_dropout=0, attn_mask_type='causal', input_layernorm=True,
                                       normalization='RMSNorm', bias=False, fuse_qkv_params=QKVFUSE, params_dtype=torch.bfloat16, qkv_format=LAYOUT, fuse_wgrad_accumulation=MAINGRAD)
        if not SHAREDLN: s.ln = te.RMSNorm(d, params_dtype=torch.bfloat16)
        s.router = nn.Linear(d, E, bias=False, dtype=torch.bfloat16)
        s.shared = te.LayerNormMLP(d, sff, normalization='RMSNorm', activation='swiglu', bias=False, params_dtype=torch.bfloat16,
                                   fuse_wgrad_accumulation=MAINGRAD, return_layernorm_output=SHAREDLN)
        s.G = groups_for(E) if PREC != 'bf16' else 1; s.eg = E // s.G
        o = dict(bias=False, device=dev, dtype=torch.bfloat16, split_alignment=128, accumulate_into_main_grad=MAINGRAD)
        if CAP > 0:   # static drop-and-pad capacity per expert (rows), fixed split sizes on the GPU
            ntok = MICRO * SEQ; s.C = int(-(-(CAP * ntok * s.k / E) // 128) * 128)
            s.csz = torch.full((s.eg,), s.C, dtype=torch.int64, device=dev)
            s.ar = torch.arange(ntok * s.k, device=dev)
        s.mlps = nn.ModuleList([te.ops.Sequential(te.ops.GroupedLinear(s.eg, d, 2 * FF, **o), te.ops.ScaledSwiGLU(),
                                                  te.ops.GroupedLinear(s.eg, FF, d, **o)) for _ in range(s.G)])

    def forward_cap(s, x, y, logits, b, t, d, fm, sh):
        # static-shape drop-and-pad routing, all kernels O(N*k): stable sort of expert ids gives each (token, slot) its rank
        # inside the expert (no tall-skinny cumsum), dropped slots get their own spare row (no atomic contention), and
        # index_copy / index_select (backward = index_select / index_add) instead of advanced-index put/gather.
        N, k, C = y.shape[0], s.k, s.C; NK = N * k
        p, idx = torch.topk(logits.float().softmax(-1), k, dim=-1)
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        cnt = torch.bincount(flat, minlength=E); start = torch.cumsum(cnt, 0) - cnt
        rank = torch.empty_like(flat).index_copy_(0, order, s.ar[:NK] - start[flat[order]])
        dest = torch.where(rank < C, flat * C + rank, E * C + s.ar[:NK])          # spare rows E*C .. E*C+NK-1 for dropped
        vals = y.unsqueeze(1).expand(N, k, d).reshape(NK, d)
        rows = torch.zeros(E * C + NK, d, device=y.device, dtype=y.dtype).index_copy(0, dest, vals)
        sc = torch.zeros(E * C + NK, device=y.device, dtype=torch.float32).index_copy(0, dest, p.reshape(-1))
        xin, scin = rows[:E * C], sc[:E * C]
        if s.G == 1: z = s.mlps[0](xin, s.csz, scin, s.csz)
        else:
            n = s.eg * C; z = torch.cat([s.mlps[g](xin[g * n:(g + 1) * n], s.csz, scin[g * n:(g + 1) * n], s.csz) for g in range(s.G)])
        z = torch.cat([z, z.new_zeros(NK, d)])                                     # spare rows -> zero output
        out = torch.index_select(z, 0, dest).view(N, k, d).sum(1).reshape(b, t, d)
        return x + out + (sh if SHAREDLN else s.shared(x, is_first_microbatch=fm))

    def forward(s, x, fm=None):
        x = x + s.attn(x, is_first_microbatch=fm)
        b, t, d = x.shape
        if SHAREDLN: sh, yn = s.shared(x, is_first_microbatch=fm); y = yn.reshape(-1, d)
        else: y = s.ln(x).reshape(-1, d)
        logits = s.router(y)
        if CAP > 0: return s.forward_cap(x, y, logits, b, t, d, fm, sh if SHAREDLN else None)
        if ROUTER == 'te':
            probs, rmap = fused_topk_with_score_function(logits, s.k, False, None, None, None, 'softmax', None)
        else:
            lf = logits.float(); p, idx = torch.topk(lf.softmax(-1), s.k, dim=-1)
            rmap = torch.zeros_like(lf, dtype=torch.int32).scatter_(1, idx, 1); probs = torch.zeros_like(lf).scatter_(1, idx, p)
        rmap = rmap.to(torch.int32)
        pm, pp, rid, pad_off, tpe_pad = te.moe_permute_and_pad_with_probs(y, probs.float(), rmap, rmap.sum(0), 128)
        sz = tpe_pad.to(torch.int64); pq = pp.to(torch.float32)
        if s.G == 1: z = s.mlps[0](pm, sz, pq, sz)
        else:
            bnd = sz.view(s.G, s.eg).sum(1).tolist(); outs = []; pos = 0
            for gi in range(s.G):
                n = bnd[gi]; szg = sz[gi * s.eg:(gi + 1) * s.eg]; outs.append(s.mlps[gi](pm[pos:pos + n], szg, pq[pos:pos + n], szg)); pos += n
            z = torch.cat(outs)
        out = te.moe_unpermute(z, rid, restore_shape=y.shape, map_type='mask', pad_offsets=pad_off).reshape(b, t, d)
        return x + out + (sh if SHAREDLN else s.shared(x, is_first_microbatch=fm))


class MoE(nn.Module):
    def __init__(s, L):
        super().__init__(); d = 2560; s.emb = nn.Embedding(V, d, dtype=torch.bfloat16); s.layers = nn.ModuleList([MoEBlock() for _ in range(L)])
        s.norm = te.RMSNorm(d, params_dtype=torch.bfloat16); s.head = te.Linear(d, V, bias=False, params_dtype=torch.bfloat16, fuse_wgrad_accumulation=MAINGRAD)

    def forward(s, x, fm=None):
        h = s.emb(x.t() if LAYOUT == 'sbhd' else x)
        for l in s.layers: h = l(h, fm)
        return s.head(s.norm(h), is_first_microbatch=fm)


if ROUTER == 'te':
    from transformer_engine.pytorch.router import fused_topk_with_score_function
if CE == 'te':
    from transformer_engine.pytorch.cross_entropy import parallel_cross_entropy
from transformer_engine.pytorch.quantized_tensor import QuantizedTensor
assert not QPARAMS or REC is not None, 'QPARAMS needs a quantised recipe'
with te.quantized_model_init(enabled=QPARAMS, recipe=REC):
    m = (Dense(L=NL) if KIND == 'dense' else MoE(NL)).to(dev)
nparam = sum(p.numel() for p in m.parameters())
if EVALMODE: m.eval()
PS = [p for p in m.parameters() if p.requires_grad]
if QPARAMS and not MAINGRAD:
    with torch.no_grad():
        MP = [(p.dequantize() if isinstance(p, QuantizedTensor) else p.detach()).float().clone().detach() for p in PS]
    QI = [i for i, p in enumerate(PS) if isinstance(p, QuantizedTensor)]; HI = [i for i, p in enumerate(PS) if not isinstance(p, QuantizedTensor)]
    opt = torch.optim.AdamW(MP, lr=1e-4, fused=True)
elif MAINGRAD:
    for p in PS:   # TE marks params exposing grad_added_to_main_grad and returns a storage-free ZeroTensor dummy wgrad
        p.main_grad = torch.zeros(p.shape, dtype=torch.float32, device=dev); p.grad_added_to_main_grad = False; p.zero_tensor_dummy_wgrad = True
    with torch.no_grad():   # master copies must be leaf tensors (dequantize() of a Parameter is otherwise part of the graph)
        MP = [(p.dequantize() if isinstance(p, QuantizedTensor) else p.detach()).float().clone().detach() for p in PS]
    MG = [p.main_grad for p in PS]
    QI = [i for i, p in enumerate(PS) if isinstance(p, QuantizedTensor)]; HI = [i for i, p in enumerate(PS) if not isinstance(p, QuantizedTensor)]
    opt = torch.optim.AdamW(MP, lr=1e-4, fused=True)
else:
    opt = torch.optim.AdamW(PS, lr=1e-4, fused=True)


def fold_grads():   # grads TE did not accumulate itself (norm gains, embedding, router) -> main_grad
    for p in PS:
        if getattr(p, 'grad_added_to_main_grad', False): p.grad_added_to_main_grad = False; p.grad = None
        elif p.grad is not None:
            if p.grad.numel(): p.main_grad.add_(p.grad)
            p.grad = None
x = torch.randint(0, V, (MICRO, SEQ), device=dev); y = torch.randint(0, V, (MICRO, SEQ), device=dev)
yl = y.t().contiguous() if LAYOUT == 'sbhd' else y   # labels in the layout of the logits


def loss_fn(out):
    if CE == 'te': return parallel_cross_entropy(out, yl, reduce_loss=True)
    return F.cross_entropy(out.reshape(-1, V), yl.reshape(-1))


def step():
    for a in range(ACC):
        fm = (a == 0) if ACC > 1 else None
        if PROF: nv.range_push('fwd')
        if REC is None: out = m(x, fm)
        else:
            with te.fp8_autocast(enabled=True, fp8_recipe=REC): out = m(x, fm)
        loss = loss_fn(out) / ACC
        if PROF: nv.range_pop(); nv.range_push('bwd')
        loss.backward(); del out
        if MAINGRAD: fold_grads()
        if PROF: nv.range_pop()
    if PROF: nv.range_push('opt')
    if QPARAMS and not MAINGRAD:
        for w, p in zip(MP, PS): w.grad = p.grad.float() if p.grad is not None else None
        opt.step(); torch._foreach_copy_([PS[i].data for i in HI], [MP[i] for i in HI])
        for i in QI: PS[i].quantize_(MP[i])
        for p in PS: p.grad = None
    elif MAINGRAD:
        for w, g in zip(MP, MG): w.grad = g
        opt.step(); torch._foreach_copy_([PS[i].data for i in HI], [MP[i] for i in HI])
        for i in QI: PS[i].quantize_(MP[i])
        torch._foreach_zero_(MG)
    else: opt.step(); opt.zero_grad(set_to_none=True)
    if PROF: nv.range_pop()


for _ in range(2): step()
import gc
if GCOFF: gc.collect(); gc.freeze(); gc.disable()
if TPROF:
    from torch.profiler import profile, ProfilerActivity
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True, record_shapes=False) as tp: step(); torch.cuda.synchronize()
    ka = tp.key_averages(group_by_stack_n=6)
    rows = sorted([e for e in ka if e.device_time_total > 0 and e.key.startswith('aten::')], key=lambda e: -e.self_device_time_total)[:14]
    tot = sum(e.self_device_time_total for e in ka if e.key.startswith('aten::'))
    for e in rows:
        st = ' <- '.join(f.split('/')[-1][:70] for f in (e.stack or [])[:6])
        print(f'TPROF {e.key:28s} self_cuda {e.self_device_time_total / 1e3:8.1f} ms  calls {e.count:6d}  | {st}', flush=True)
    print(f'TPROF aten self-cuda total {tot / 1e3:.1f} ms in one step', flush=True)
    sys.exit(0)
torch.cuda.synchronize(); n = max(2, 16 // ACC)
if PROF: torch.cuda.profiler.start()
t0 = time.time()
for _ in range(n): step()
torch.cuda.synchronize(); dt = (time.time() - t0) / n
if PROF: torch.cuda.profiler.stop()
res = dict(kind=KIND, prec=PREC, layers=NL, micro=MICRO, acc=ACC, layout=LAYOUT, maingrad=MAINGRAD, qparams=QPARAMS, sharedln=SHAREDLN, evalmode=EVALMODE, qkvfuse=QKVFUSE, gcoff=GCOFF, cap=CAP, norht=NORHT, lastbf16=LASTBF16, ce=CE, router=ROUTER, fp8dpa=FP8DPA, E=E if KIND == 'moe' else None,
           FF=FF if KIND == 'moe' else None, prof=PROF, params=nparam, step_s=round(dt, 4), tok_s=round(ACC * MICRO * SEQ / dt),
           mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
print('BENCH', json.dumps(res), flush=True)
