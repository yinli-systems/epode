#!/usr/bin/env python3
"""Single-process checks of OuterSync17 v4: (1) one worker, same inputs as v3 -> identical theta, momentum, error
feedback and diff; (2) the state saved at a checkpoint step reloads with the same signature and re-runs the round to the
same result.  usage: sync_unit17.py /tmp/dir"""
import os, shutil, sys, torch
import outer_sync17 as V4, outer_sync17_v3 as V3

D = sys.argv[1]; shutil.rmtree(D, ignore_errors=True)
N, NB = 300_000_123, 4 * 44            # parameter values (not a multiple of BLOCK or CH) + MoE bias values


def make(seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    ps = [torch.randn(min(2**27, N - i), device='cuda', generator=g) * .02 for i in range(0, N, 2**27)]
    return ps, [torch.randn(NB, device='cuda', generator=g)]


def perturb(ps, bs, seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    for p in ps + bs:
        p.add_(torch.randn(p.shape, device='cuda', generator=g) * 1e-3)


def run(mod, tag, rounds=3, **kw):
    ps, bs = make(1)
    o = getattr(mod, 'OuterSync17')(ps, bs, f'{D}/{tag}', 0, 1, every=1, overlap=1, emit=lambda d: None, state_dir=f'{D}/{tag}_st', **kw)
    for r in range(1, rounds + 1):
        perturb(ps, bs, r); o.start(r); perturb(ps, bs, 100 + r); o.finish(r)
    return o, ps, bs


o3, p3, b3 = run(V3, 'v3')
o4, p4, b4 = run(V4, 'v4')
same = lambda a, b: torch.equal(a, b)
print('theta equal', same(o3.theta, o4.theta), 'm equal', same(o3.m, o4.m), 'err equal', same(o3.err, o4.err), 'diff equal', same(o3.diff, o4.diff))
print('live equal', all(torch.equal(a, b) for a, b in zip(p3 + b3, p4 + b4)))
# ---- save / resume: checkpoint at step 4 (round 3 starts there), crash, resume at step 4 and redo round 3
o5, p5, b5 = run(V4, 'v5', rounds=3, save_every=2)
perturb(p5, b5, 4); o5.start(4); perturb(p5, b5, 104)
o5.finish(4); ref_theta = o5.theta.clone()
# the trainer checkpoint at step 4 is the live weights at o5.start(4): rebuild them
p6, b6 = run(V4, 'v6', rounds=3)[1:]
perturb(p6, b6, 4)
o6 = V4.OuterSync17(p6, b6, f'{D}/v5', 0, 1, every=1, overlap=1, emit=print, state_dir=f'{D}/v5_st', step=4, save_every=2)
perturb(p6, b6, 104); o6.finish(4)
print('resume: theta after redo equal', torch.equal(ref_theta, o6.theta),
      'live equal', all(torch.equal(a, b) for a, b in zip(p5 + b5, p6 + b6)))
print('states kept', sorted(os.listdir(f'{D}/v5_st')))
print('UNIT_DONE')
