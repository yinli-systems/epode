#!/usr/bin/env python3
"""Cross-worker model for evaluation (2026-11-12).

The two workers train on their own between syncs, so at the same step their checkpoints differ (ARC-Challenge: up to
3.5 points). The model the run is converging to is their mean. This tool builds that mean as one file which is
bit-identical on both pods, so a score no longer depends on which worker was scored.

  xw20.py export <ckpt.pt> <out.f16.pt>            model weights only: matrices in float16 (the eval loader rounds them to
                                                    bfloat16 anyway), norms, router, scalars and MoE balancing biases stay float32
                                                    as in the eval loader (14 GB instead of 42 GB)
  xw20.py mean   <out.f16.pt> <a.f16.pt> <b.f16.pt> [...]   mean in float32 of the float16 inputs (sorted by name, so
                                                    both pods add in the same order), stored as float16; for two
                                                    inputs it also prints dist = |a - b| / |a|, the workers' distance
  xw20.py sha    <file.f16.pt>                      sha256 over all tensors in key order (to compare the pods)
"""
import hashlib, sys, torch
torch.set_num_threads(4)


def load(p):
    return torch.load(p, map_location='cpu', weights_only=False, mmap=True)


def sha(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(memoryview(sd[k].contiguous().numpy()).cast('B'))
    return h.hexdigest()[:16]


cmd = sys.argv[1]
if cmd == 'export':
    ck = load(sys.argv[2]); m = ck['model']
    half = lambda k, v: v.is_floating_point() and v.dim() >= 2 and not k.endswith('router')
    bad = [k for k, v in m.items() if half(k, v) and float(v.abs().max()) > 6.0e4]
    assert not bad, f'values beyond the float16 range in {bad[:3]}'
    out = {k: (v.half() if half(k, v) else v.clone()) for k, v in m.items()}
    torch.save(dict(model=out, step=ck['step'], cfg=ck.get('cfg'), source=sys.argv[2]), sys.argv[3])
    print('XW_EXPORT', sys.argv[3], 'step', ck['step'], 'tensors', len(out), 'sha', sha(out))
elif cmd == 'mean':
    ins = sorted(sys.argv[3:]); cks = [load(p) for p in ins]; ref = cks[0]['model']
    assert all(c['model'].keys() == ref.keys() for c in cks), 'different tensors'
    out = {}; d2 = n2 = 0.0
    for k, v in ref.items():
        if v.is_floating_point():
            acc = v.float().clone()
            for c in cks[1:]:
                acc += c['model'][k].float()
            if len(cks) == 2:                                   # how far apart the two workers are: |a - b| / |a|
                d2 += float((v.float() - cks[1]['model'][k].float()).pow(2).sum()); n2 += float(v.float().pow(2).sum())
            out[k] = (acc / len(cks)).to(v.dtype)
        else:
            assert all(torch.equal(c['model'][k], v) for c in cks[1:]), f'integer tensor {k} differs'
            out[k] = v.clone()
    torch.save(dict(model=out, step=cks[0]['step'], steps=[c['step'] for c in cks], cfg=cks[0].get('cfg'), averaged=ins), sys.argv[2])
    print('XW_MEAN', sys.argv[2], 'of', len(ins), 'steps', [c['step'] for c in cks], 'dist', round((d2 / n2) ** 0.5, 5) if n2 else None, 'sha', sha(out))
elif cmd == 'sha':
    print('XW_SHA', sys.argv[2], sha(load(sys.argv[2])['model']))
