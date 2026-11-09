"""Where does a training step's GPU time go? Profiles forward+backward of a 6-layer proxy (same build as bench_moe7b) and
prints CUDA time per kernel family. usage: prof_moe.py <cfg.json> <tag> [micro]"""
import json, sys, collections, os, torch
sys.argv += [] ; import bench_moe7b as B
import keyframe_extreme_backend as backend, kf12_model as KF, keyframe_train_take5_v4 as K
cfg = dict(json.load(open(sys.argv[1])), n_layer=6, global_every=4); tag = sys.argv[2]; micro = int(sys.argv[3]) if len(sys.argv) > 3 else 8
torch.backends.cuda.matmul.allow_tf32 = True; torch._dynamo.config.recompile_limit = 64
backend.configure_performance(True); backend.enable_fa4(); KF.compile_muon()
if os.environ.get('KF_FUSED_SWIGLU'):
    import moe14; moe14.install()
import numpy as np
model, c = B.build(cfg); shadow = K.Shadow(model); rng = np.random.default_rng(0)
data = [B.batch(c, micro, rng) for _ in range(2)]; moes = [b.ffn for b in model.blocks if b.is_moe]
def step(i):
    x, y, mk = data[i % 2]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss, aux = model(x, y, mk)
    (loss + aux).backward(); model.zero_grad(set_to_none=True)
    for m in moes: m.load.zero_()
with shadow.on(train=True):
    for i in range(6): step(i)
    torch.cuda.synchronize()
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
        for i in range(3): step(i)
        torch.cuda.synchronize()
from torch.autograd import DeviceType
kern = [e for e in p.key_averages() if e.device_type == DeviceType.CUDA]
tot = sum(e.self_device_time_total for e in kern)
def fam(n):
    n = n.lower()
    for k, f in (('flash', 'attention FA4'), ('fmha', 'attention FA4'), ('grouped', 'expert grouped GEMM'), ('groupedgemm', 'expert grouped GEMM'),
                 ('gemmuniversal', 'expert grouped GEMM (cutlass)'), ('nvjet', 'dense GEMM (cuBLAS)'), ('gemm', 'dense GEMM other'), ('xmma', 'dense GEMM other'),
                 ('triton_', 'triton fused (compiled)'), ('_ce', 'cross-entropy'), ('scatter', 'scatter/gather/index'), ('gather', 'scatter/gather/index'),
                 ('index', 'scatter/gather/index'), ('sort', 'routing sort/topk'), ('topk', 'routing sort/topk'), ('cumsum', 'routing sort/topk'),
                 ('functor_add<float>', 'fp32 grad add'), ('copy', 'copy/cast'), ('cast', 'copy/cast'), ('memcpy', 'memcpy'), ('memset', 'memset'),
                 ('reduce', 'reductions'), ('elementwise', 'elementwise other')):
        if k in n: return f
    return 'other'
agg = collections.Counter(); top = []
for e in kern:
    agg[fam(e.key)] += e.self_device_time_total; top.append((e.self_device_time_total, e.key[:120]))
print('PROF', tag, 'gpu_kernel_ms_per_step', round(tot / 3 / 1000, 2))
for k, v in agg.most_common(): print(f'  {k:24s} {100*v/tot:5.1f}%')
for t, k in sorted(top, reverse=True)[:25]: print(f'   {100*t/tot:5.1f}%  {k}')
print('PROF_DONE', tag, flush=True)
