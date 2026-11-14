# Weighted combination of checkpoints ('model' state dicts): sum_i w_i * theta_i in fp32, stored in each tensor's dtype.
# usage: soup3.py <out.f16.pt> <ckpt>:<weight> <ckpt>:<weight> [...]   weights are fractions (1/3, 3/4, -1/2) summing to 1;
# a negative weight extrapolates (3/2 and -1/2 = latest + half the latest step).
# Checks: identical key lists; non-float tensors equal (else the first is kept and reported); CHECK lines give, for a
# sample of tensors, |out - first| / |second - first|, which must equal |w_second| (two inputs) or be printed for reading.
import os, random, sys, time
from fractions import Fraction
import torch
out, *spec = sys.argv[1:]
ins = [s.rsplit(':', 1)[0] for s in spec]; ws = [Fraction(s.rsplit(':', 1)[1]) for s in spec]
assert len(ins) >= 2 and sum(ws) == 1, f'weights must sum to 1: {ws}'
t0 = time.time()
cks = [torch.load(p, map_location='cpu', mmap=True, weights_only=False) for p in ins]
sds = [c['model'] for c in cks]
keys = list(sds[0])
assert all(list(sd) == keys for sd in sds[1:]), 'key lists differ'
new, diff = {}, []
for k in keys:
    v = sds[0][k]
    if torch.is_floating_point(v):
        acc = torch.zeros(v.shape, dtype=torch.float32)
        for sd, w in zip(sds, ws):
            acc += float(w) * sd[k].float()
        new[k] = acc.to(v.dtype)
    else:
        if not all(torch.equal(v, sd[k]) for sd in sds[1:]): diff.append(k)
        new[k] = v.clone()
fl = [k for k in keys if torch.is_floating_point(sds[0][k]) and sds[0][k].numel() > 1000]
for k in random.Random(0).sample(fl, min(4, len(fl))):
    a, b, s = (t.float() for t in (sds[0][k], sds[1][k], new[k]))
    print('CHECK', k, 'ratio', round((s - a).norm().item() / max((b - a).norm().item(), 1e-12), 4), flush=True)
print('NONFLOAT_DIFFER', len(diff), diff[:5], flush=True)
meta = {kk: vv for kk, vv in cks[0].items() if kk != 'model'}
meta.update(model=new, soup_of=[f'{p}:{w}' for p, w in zip(ins, ws)])
torch.save(meta, out + '.part'); os.replace(out + '.part', out)
print('SOUP3_OK', os.path.basename(out), [str(w) for w in ws], round(time.time() - t0), 's', flush=True)
