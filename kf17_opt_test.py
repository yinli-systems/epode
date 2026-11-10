#!/usr/bin/env python3
"""kf17_opt.NorMuon17 against kf13_opt.NorMuon: same parameters, gradients and state for several steps.
  equivalence  every 7B parameter layout (scaled down) + two real expert shapes: max |dp| relative to the update size,
               bf16 momentum buffer mismatches, second-moment relative difference
  speed        ms per optimizer step on real shapes (min over repeats: the GPU may be shared with a trainer)
  ns           newton_schulz17 (baddbmm) against K.newton_schulz: difference and time
usage: kf17_opt_test.py [--real] [--mem-frac 0.1]"""
import argparse, json, sys, time
import torch
sys.path.insert(0, '/opt/keyframe-v12-20261106')
import keyframe_train_take5_v4 as K, kf12_model as KF
from kf13_opt import NorMuon
from kf17_opt import NorMuon17, newton_schulz17

ap = argparse.ArgumentParser(); ap.add_argument('--real', action='store_true'); ap.add_argument('--mem-frac', type=float, default=0.1)
a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(a.mem_frac)
KF.compile_muon()                                             # as the trainer does
NS = K.newton_schulz


def make(shape, split, seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    p = torch.nn.Parameter(torch.randn(shape, device='cuda', generator=g) * 0.02)
    if split > 1:
        p.ns_split = split
    return p


def run(shape, split, steps=4, wd=0.1, lr=3e-3, seed=0, timeit=False):
    p0, p1 = make(shape, split, seed), make(shape, split, seed)
    o0, o1 = NorMuon([p0], lr=lr, wd=wd, orthogonalize=NS), NorMuon17([p1], lr=lr, wd=wd, orthogonalize=NS)
    g = torch.Generator(device='cuda').manual_seed(seed + 1)
    res = dict(shape=list(shape), split=split, wd=wd)
    for t in range(steps):
        gr = torch.randn(shape, device='cuda', generator=g) * (1e-3 * (1 + t))
        before = p0.detach().clone()
        p0.grad, p1.grad = gr.clone(), gr.clone()
        o0.step(); o1.step()
        upd = (p0.detach() - before).abs().max().item()
        res[f'step{t}'] = dict(dp_max=(p0.detach() - p1.detach()).abs().max().item(), update_max=upd,
                               rel=(p0.detach() - p1.detach()).abs().max().item() / max(upd, 1e-30),
                               buf_mismatch=(o0.state[p0]['buf'] != o1.state[p1]['buf']).float().mean().item(),
                               buf_dmax=(o0.state[p0]['buf'].float() - o1.state[p1]['buf'].float()).abs().max().item(),
                               v_rel=((o0.state[p0]['v'] - o1.state[p1]['v']).abs() / o0.state[p0]['v'].abs().clamp_min(1e-30)).max().item())
    if timeit:
        for name, opt, p in (('old', o0, p0), ('new', o1, p1)):
            ts = []
            for _ in range(12):
                p.grad = gr
                torch.cuda.synchronize(); t0 = time.perf_counter(); opt.step(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
            res[f'ms_{name}'] = round(min(ts) * 1e3, 2); res[f'ms_{name}_median'] = round(sorted(ts)[len(ts) // 2] * 1e3, 2)
    return res


SMALL = [((6, 64, 96), 2), ((6, 96, 48), 1), ((128, 96), 2), ((32, 96), 2), ((96, 96), 1), ((384, 96), 2), ((96, 288), 1), ((5, 70, 50), 1), ((3, 50, 70), 1)]
bad = 0
for shape, split in SMALL:
    for wd in (0.1, 0.0):
        r = run(shape, split, wd=wd)
        worst = max(r[f'step{t}']['rel'] for t in range(4)); vr = max(r[f'step{t}']['v_rel'] for t in range(4)); bm = max(r[f'step{t}']['buf_mismatch'] for t in range(4))
        ok = worst < 2e-3 and vr < 1e-4
        bad += not ok
        print('EQ', 'ok ' if ok else 'BAD', json.dumps(dict(shape=shape, split=split, wd=wd, dp_rel_max=round(worst, 7), v_rel_max=round(vr, 9), buf_mismatch_frac=round(bm, 6),
                                                          buf_dmax=max(r[f'step{t}']['buf_dmax'] for t in range(4)))), flush=True)
if a.real:
    for shape, split, name in (((44, 2048, 2048), 2, 'expert w13'), ((44, 2048, 1024), 1, 'expert w2'), ((4096, 2048), 2, 'attn wqg / shared w13'), ((2048, 2048), 1, 'wo / shared w2')):
        r = run(shape, split, steps=3, timeit=True)
        worst = max(r[f'step{t}']['rel'] for t in range(3)); bad += worst >= 2e-3
        print('REAL', name, json.dumps(dict(shape=shape, dp_rel_max=round(worst, 7), v_rel_max=max(r[f'step{t}']['v_rel'] for t in range(3)),
                                            buf_mismatch_frac=round(max(r[f'step{t}']['buf_mismatch'] for t in range(3)), 6),
                                            ms_old=r['ms_old'], ms_new=r['ms_new'], ms_old_median=r['ms_old_median'], ms_new_median=r['ms_new_median'])), flush=True)
    for shape, name in (((88, 1024, 2048), 'expert w13'), ((44, 2048, 1024), 'expert w2')):
        u = torch.randn(shape, device='cuda').bfloat16()
        x0, x1 = NS(u), newton_schulz17(u)
        rel = ((x0.float() - x1.float()).norm() / x0.float().norm()).item()
        tt = {}
        for nm, fn in (('old', NS), ('new', newton_schulz17)):
            ts = []
            for _ in range(10):
                torch.cuda.synchronize(); t0 = time.perf_counter(); fn(u); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
            tt[nm] = round(min(ts) * 1e3, 2)
        print('NS', name, json.dumps(dict(shape=shape, rel_diff=round(rel, 6), ms_old=tt['old'], ms_new=tt['new'])), flush=True)
print('OPT17_TEST', 'PASS' if not bad else f'FAIL ({bad})', flush=True)
