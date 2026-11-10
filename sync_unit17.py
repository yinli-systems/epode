#!/usr/bin/env python3
"""Single-process checks of OuterSync17: (1) land=1, one worker, same inputs as v3 -> identical theta, momentum, error
feedback, diff and live weights; (2) land=8 -> identical theta and momentum, live weights equal to bf16 precision of
the update; (3) the state saved at a checkpoint step reloads and re-runs the round to the same result (land=8).
usage: sync_unit17.py /tmp/dir"""
import os, shutil, sys, torch
import outer_sync17 as V, outer_sync17_v3 as V3

D = sys.argv[1]; shutil.rmtree(D, ignore_errors=True)
N, NB = 300_000_123, 4 * 44


def make(seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    ps = [torch.randn(min(2**27, N - i), device='cuda', generator=g) * .02 for i in range(0, N, 2**27)]
    return ps, [torch.randn(NB, device='cuda', generator=g)]


def perturb(ps, bs, seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    for p in ps + bs:
        p.add_(torch.randn(p.shape, device='cuda', generator=g) * 1e-3)


def run(mod, tag, rounds=3, every=40, **kw):
    ps, bs = make(1)
    o = mod.OuterSync17(ps, bs, f'{D}/{tag}', 0, 1, every=every, overlap=1, emit=lambda d: None, state_dir=f'{D}/{tag}_st', **kw)
    for r in range(1, rounds + 1):
        perturb(ps, bs, r); o.start(r * every); perturb(ps, bs, 100 + r); o.finish(r * every)
        for k in range(1, 4):
            if hasattr(o, 'landing') and o.landing:
                o._land()
    if hasattr(o, 'close'):
        o.close(rounds * every)
    return o, ps, bs


o3, p3, b3 = run(V3, 'v3')
o1, p1, b1 = run(V, 'land1', land=1)
print('land=1 vs v3: theta', torch.equal(o3.theta, o1.theta), 'm', torch.equal(o3.m, o1.m), 'err', torch.equal(o3.err, o1.err),
      'diff', torch.equal(o3.diff, o1.diff), 'live', all(torch.equal(a, b) for a, b in zip(p3 + b3, p1 + b1)))
o8, p8, b8 = run(V, 'land8', land=8)
dl = max((a - b).abs().max().item() for a, b in zip(p1 + b1, p8 + b8)); upd = max((a - b).abs().max().item() for a, b in zip(p1, make(1)[0]))
print('land=8 vs land=1: theta', torch.equal(o1.theta, o8.theta), 'm', torch.equal(o1.m, o8.m), 'live max|diff|', f'{dl:.2e}',
      'vs total movement', f'{upd:.2e}', 'ratio', f'{dl / upd:.2e}')
# resume: checkpoint at step 80 (round 2 starts there), crash, resume and redo round 2
oa, pa, ba = run(V, 'res', rounds=1, land=8, save_every=40)
perturb(pa, ba, 2); live_at_80 = [t.clone() for t in pa + ba]; oa.start(80); perturb(pa, ba, 102); oa.finish(80); oa.close(80)
ref = oa.theta.clone(); oa.release()
pr, br = make(1); [t.copy_(v) for t, v in zip(pr + br, live_at_80)]
ob = V.OuterSync17(pr, br, f'{D}/res', 0, 1, every=40, overlap=1, emit=print, state_dir=f'{D}/res_st', step=80, save_every=40, land=8)
perturb(pr, br, 102); ob.finish(80); ob.close(80)
print('resume: theta after redo equal', torch.equal(ref, ob.theta), 'live equal', all(torch.equal(a, b) for a, b in zip(pa + ba, pr + br)))
print('states kept', sorted(os.listdir(f'{D}/res_st')))
print('UNIT_DONE')
