#!/usr/bin/env python3
"""Where a serving-size prefill spends its GPU time (round 3d): torch.profiler kernel totals by category for one prompt of
32 / 512 / 2048 tokens (fused prefill path, logits of the last token), then MoE layer 5 on its real input at 512 tokens:
the routed path of decode (_moe_routed, BM 16) and Triton grouped tiles, and 512 + 16 rows (prefill plus a decode batch in
one call) against 512 and 16 alone: the weight reads a mixed step would share. Times: CUDA events, median of 20.
usage: prof_prefill.py <port dir> <ckpt.f16.pt>"""
import collections, json, sys
import torch
sys.path.insert(0, sys.argv[1]); import modeling_epode as ME
R = '/opt/keyframe-v12-20261106'; sys.path.insert(1, R)
torch.backends.cuda.enable_cudnn_sdp(False)
import lm_eval17
from torch.profiler import profile, ProfilerActivity
model = lm_eval17.build_direct(sys.argv[2], R + '/kf7b65_cfg.json').eval()
model._fused_prepare()
g = torch.Generator().manual_seed(0)
ids = lambda n: torch.randint(1000, 31999, (1, n), generator=g).cuda()


def ms(fn, n=20):
    fn(); torch.cuda.synchronize(); ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return round(sorted(ts)[len(ts) // 2], 3)


def cat(name):
    n = name.lower()
    for k, keys in (('moe_up', ['_k_moe_up']), ('moe_down', ['_k_moe_down']), ('route/align', ['_k_route', '_k_align', 'sort', 'scan', 'searchsorted', 'index', 'scatter', 'cumsum', 'radix']),
                    ('flash_attn', ['_k_flash']), ('prep_rope', ['_k_prep']), ('norm/combine', ['_k_rms', '_k_combine', '_k_embed']),
                    ('silu', ['_k_silu']), ('softcap', ['_k_softcap']), ('gemm', ['gemm', 'cutlass', 'sm90', 'sm100', 'sm120', 'xmma', 'nvjet', 'ampere', 'cublas'])):
        if any(x in n for x in keys):
            return k
    return 'other'


with torch.no_grad():
    for n in (32, 512, 2048):
        x = ids(n)
        f = lambda: model(input_ids=x, use_cache=False, logits_to_keep=1)
        t = ms(f)
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            f(); torch.cuda.synchronize()
        tot, cnt = collections.Counter(), collections.Counter()
        for e in p.key_averages():
            if e.device_type.name == 'CUDA' or getattr(e, 'self_device_time_total', 0):
                tot[cat(e.key)] += e.self_device_time_total / 1000; cnt[cat(e.key)] += e.count
        gpu = sum(tot.values())
        print('PROF n=%d wall_ms %.2f gpu_ms %.2f kernels %d %s' % (n, t, gpu, sum(cnt.values()),
              json.dumps({k: [round(v, 2), cnt[k]] for k, v in tot.most_common()})), flush=True)

    m = model.blocks[5].ffn
    stash = {}
    orig = m.fused_tail
    m.fused_tail = lambda h32, h16, *a: (stash.setdefault('x', (h32.clone(), h16.clone())), orig(h32, h16, *a))[1]
    model(input_ids=ids(1024), use_cache=False, logits_to_keep=1)
    m.fused_tail = orig
    h32, h16 = stash['x']
    res = {}
    for T in (16, 512, 528):
        a32, a16 = h32[:T].contiguous(), h16[:T].contiguous()
        res['routed_T%d' % T] = ms(lambda: ME._moe_routed(m, a32, a16))
        for cfg in (dict(), dict(BM=32, BNU=64, BND=64, BK=64, WU=4, WD=4, SU=4, SD=4), dict(BM=16, BNU=64, BND=64, BK=64, WU=4, WD=4, SU=4, SD=4),
                    dict(BM=32, BNU=128, BND=128, BK=64, WU=4, WD=4, SU=3, SD=3), dict(BM=64, BNU=64, BND=64, BK=64, WU=4, WD=4, SU=3, SD=3)):
            key = 'tgrouped_T%d_%s' % (T, '_'.join('%s%s' % kv for kv in cfg.items()) or 'default')
            try:
                res[key] = ms(lambda: ME._moe_grouped_triton(m, a32, a16, cfg))
            except Exception as e:                                   # a tile that does not fit shared memory
                res[key] = 'error ' + type(e).__name__
        res['shared_T%d' % T] = ms(lambda: ME._mlp_fused(m.shared, a16))
    print('MOE5 %s' % json.dumps(res), flush=True)
    a = model.blocks[5].attn
    for T in (16, 512, 528):
        xx = h16[:T].contiguous()
        res2 = ms(lambda: ME._lin(xx, a._wqkv)), ms(lambda: ME._lin(xx[:, :a.wo.weight.size(1)] if a.wo.weight.size(1) <= xx.size(1) else xx, a.wo.weight))
        print('PROJ5 T=%d qkvg_ms %.3f wo_ms %.3f' % (T, *res2), flush=True)
print('PROF_DONE', flush=True)
