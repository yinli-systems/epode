#!/usr/bin/env python3
"""Prefill MoE layer: torch._grouped_mm experts vs the Triton grouped GEMMs (_moe_grouped_triton) at several tile configs,
on layer 5's real input for 8 x 2048 random tokens (bench_speed.py's generator): milliseconds per layer call (median of
20, CUDA events) and the relative difference of the layer output against the grouped_mm path. Then the whole prefill
forward with EPODE_MOE_TGROUPED on and off, and the decode step with the side stream on and off (must be bit-identical).
usage: bench_grouped.py <port dir> <ckpt.f16.pt>"""
import json, sys, time
import torch
sys.path.insert(0, sys.argv[1]); import modeling_epode as ME
R = '/opt/keyframe-v12-20261106'; sys.path.insert(1, R)
torch.backends.cuda.enable_cudnn_sdp(False)
import lm_eval17
model = lm_eval17.build_direct(sys.argv[2], R + '/kf7b65_cfg.json').eval()
c = model.config
g = torch.Generator().manual_seed(0)
ids = lambda b, n: torch.randint(1000, 31999, (b, n), generator=g).cuda()

def ms(fn, n=20):
    fn(); torch.cuda.synchronize(); ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]

with torch.no_grad():
    blk = model.blocks[5]; got = {}
    hk = blk.ffn.register_forward_hook(lambda m, i, o: got.setdefault('x', i[0].detach().clone()))
    ME.FUSED_PREFILL = False; model(ids(8, 2048), use_cache=False); hk.remove(); ME.FUSED_PREFILL = True
    h32 = got['x'].reshape(-1, c.d).float().contiguous(); h16 = h32.to(torch.bfloat16)
    xres = torch.randn_like(h32); nw = model.blocks[6].n1.weight
    def tail(tg, cfg=None):
        ME.MOE_TGROUPED = tg
        if cfg: ME.TGROUPED_CFG.update(cfg)
        xn = xres.clone(); hn = torch.empty_like(h16)
        blk.ffn.fused_tail(h32, h16, xn, nw, hn)
        return xn
    base = tail(False); t0 = ms(lambda: tail(False))
    print('GROUPED grouped_mm path: %.3f ms per layer' % t0, flush=True)
    keep = dict(ME.TGROUPED_CFG)
    best = None
    for cfg in (dict(BM=64, BNU=64, BND=128, BK=64, WU=8, WD=8, SU=3, SD=3), dict(BM=64, BNU=64, BND=64, BK=64, WU=4, WD=4, SU=4, SD=4),
                dict(BM=128, BNU=64, BND=128, BK=64, WU=8, WD=8, SU=2, SD=2), dict(BM=128, BNU=32, BND=64, BK=64, WU=4, WD=4, SU=3, SD=3),
                dict(BM=64, BNU=128, BND=128, BK=32, WU=8, WD=8, SU=3, SD=3), dict(BM=128, BNU=64, BND=128, BK=32, WU=8, WD=8, SU=3, SD=3)):
        ME.TGROUPED_CFG.clear(); ME.TGROUPED_CFG.update(keep)
        try:
            y = tail(True, cfg); t = ms(lambda: tail(True, cfg))
            rel = ((y - xres) - (base - xres)).norm() / (base - xres).norm()
            print('GROUPED triton %s: %.3f ms per layer, rel diff of the MoE output %.2e' % (json.dumps(cfg), t, rel.item()), flush=True)
            if best is None or t < best[0]: best = (t, cfg)
        except Exception as e:
            print('GROUPED triton %s failed: %s' % (json.dumps(cfg), repr(e)[:200]), flush=True)
    ME.TGROUPED_CFG.clear(); ME.TGROUPED_CFG.update(keep)
    if best: ME.TGROUPED_CFG.update(best[1]); print('GROUPED best', json.dumps(best[1]), '%.3f ms vs %.3f' % (best[0], t0), flush=True)
    for b, n in ((8, 2048), (32, 512)):
        x = ids(b, n)
        for tg in (False, True):
            ME.MOE_TGROUPED = tg
            t = ms(lambda: model(input_ids=x, use_cache=False).logits, 5)
            print('PREFILL %dx%d tgrouped=%s: %.1f ms, %.0f tok/s' % (b, n, tg, t, b * n / (t / 1000)), flush=True)
    # decode step: side stream on / off must give identical logits
    for B in (1, 32):
        x = ids(B, 256); am = torch.ones_like(x); outs = []
        for streams in (False, True):
            ME.DECODE_STREAMS = streams
            o = model(input_ids=x, attention_mask=am, use_cache=True, logits_to_keep=1)
            st = model._static_state(x, am, 8, o.past_key_values, o.logits[:, -1].argmax(-1)); del o
            st['logits'] = torch.empty(B, c.vocab_size, device='cuda'); model._fused_prepare()
            r = []
            for _ in range(4): model._fused_step(st); r.append(st['logits'].clone())
            outs.append(torch.stack(r))
        print('DECODE B=%d side stream on vs off: max |diff| %.3g' % (B, (outs[0] - outs[1]).abs().max().item()), flush=True)
print('BENCH_GROUPED_DONE', flush=True)
