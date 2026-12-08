#!/usr/bin/env python3
"""deepopt: numerics + timing of deepopt_fork ops vs the original composition (autocast RMSNorm -> FP32, one cast per consumer).

Reference A = the original Python composition under torch.compile (what training runs), reference B = the same in eager.
Reports max abs / max rel (vs max |ref|) differences of every forward output and every input gradient, fork vs A, and A vs B
(the natural spread between two correct implementations), plus the count of BF16 elements that differ. Timing: CUDA events,
fwd+bwd, median of 20 after warmup, AB/BA alternated. One GPU, ~1 minute.
"""
import json, sys, time
import torch
sys.path.insert(0, '/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner')
import deepopt_fork as F

torch.manual_seed(0)
dev = 'cuda'
D = 3072
RES = {}


def stats(a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    return dict(max_abs=d.max().item(), rel_to_max=(d.max() / b.abs().max().clamp_min(1e-30)).item(),
                n_diff=int((d > 0).sum().item()), n=a.numel())


def ref_n1(x, w):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = torch.nn.functional.rms_norm(x, (D,), w, None)
        return h.bfloat16(), h.bfloat16()


def ref_n2(x, a, w):
    xm = x + a
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = torch.nn.functional.rms_norm(xm, (D,), w, None)
    return xm, h, h.bfloat16(), h.bfloat16()


def fork_n1(x, w):
    a, b, _ = F.fork2(x, w); return a, b


def fork_n2(x, a, w):
    xm, h32, he, hs, _ = F.addfork3(x, a, w); return xm, h32, he, hs


cref_n1 = torch.compile(ref_n1, dynamic=False); cref_n2 = torch.compile(ref_n2, dynamic=False)
cfork_n1 = torch.compile(fork_n1, dynamic=False); cfork_n2 = torch.compile(fork_n2, dynamic=False)


def run(fn, inputs, gouts):
    ins = [t.detach().clone().requires_grad_(t.dtype.is_floating_point) for t in inputs]
    outs = fn(*ins)
    if outs[1].dtype == torch.float32 and len(outs) == 4:
        pass
    torch.autograd.backward(list(outs), list(gouts))
    return [o.detach() for o in outs], [t.grad for t in ins]


for M in (49152, 32768):
    x = (torch.randn(M, D, device=dev) * 1.7).bfloat16()
    a = (torch.randn(M, D, device=dev) * 0.3).bfloat16()
    w = (torch.rand(D, device=dev) * 0.6 + 0.2).float()
    # n1
    g = [torch.randn(M, D, device=dev).bfloat16() * 1e-3, torch.randn(M, D, device=dev).bfloat16() * 1e-3]
    oA, gA = run(cref_n1, [x, w], g); oB, gB = run(ref_n1, [x, w], g); oF, gF = run(fork_n1, [x, w], g)
    oC, gC = run(cfork_n1, [x, w], g)
    RES[f'n1_M{M}'] = dict(fork_vs_compiledref=dict(out0=stats(oF[0], oA[0]), out1=stats(oF[1], oA[1]), dx=stats(gF[0], gA[0]), dw=stats(gF[1], gA[1])),
                           eager_vs_compiledref=dict(out0=stats(oB[0], oA[0]), dx=stats(gB[0], gA[0]), dw=stats(gB[1], gA[1])),
                           compiledfork_vs_fork=dict(out0=stats(oC[0], oF[0]), dx=stats(gC[0], gF[0]), dw=stats(gC[1], gF[1])))
    # n2
    g2 = [torch.randn(M, D, device=dev).bfloat16() * 1e-3, torch.randn(M, D, device=dev) * 1e-4,
          torch.randn(M, D, device=dev).bfloat16() * 1e-3, torch.randn(M, D, device=dev).bfloat16() * 1e-3]
    oA, gA = run(cref_n2, [x, a, w], g2); oB, gB = run(ref_n2, [x, a, w], g2); oF, gF = run(fork_n2, [x, a, w], g2)
    RES[f'n2_M{M}'] = dict(fork_vs_compiledref=dict(xm=stats(oF[0], oA[0]), h32=stats(oF[1], oA[1]), he=stats(oF[2], oA[2]),
                                                    dx=stats(gF[0], gA[0]), da=stats(gF[1], gA[1]), dw=stats(gF[2], gA[2])),
                           eager_vs_compiledref=dict(h32=stats(oB[1], oA[1]), he=stats(oB[2], oA[2]), dx=stats(gB[0], gA[0]), dw=stats(gB[2], gA[2])))
    # timing fwd+bwd (compiled ref vs fork), AB/BA
    def t_one(fn, ins, gs, n=20):
        ts = []
        for _ in range(n):
            ii = [t.detach().requires_grad_(t.dtype.is_floating_point) for t in ins]
            s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s0.record(); outs = fn(*ii); torch.autograd.backward(list(outs), list(gs)); s1.record(); torch.cuda.synchronize()
            ts.append(s0.elapsed_time(s1))
        ts.sort(); return ts[len(ts) // 2]
    for _ in range(3):
        t_one(cref_n1, [x, w], g, 3); t_one(fork_n1, [x, w], g, 3); t_one(cref_n2, [x, a, w], g2, 3); t_one(fork_n2, [x, a, w], g2, 3)
    tm = dict(n1_ref=[], n1_fork=[], n2_ref=[], n2_fork=[])
    for k in range(3):
        order = [('n1_ref', cref_n1, [x, w], g), ('n1_fork', fork_n1, [x, w], g), ('n2_ref', cref_n2, [x, a, w], g2), ('n2_fork', fork_n2, [x, a, w], g2)]
        if k % 2: order = order[::-1]
        for name, fn, ins, gs in order:
            tm[name].append(t_one(fn, ins, gs))
    RES[f'timing_ms_M{M}'] = {k: sorted(v)[1] for k, v in tm.items()}
print(json.dumps(RES, indent=1))
