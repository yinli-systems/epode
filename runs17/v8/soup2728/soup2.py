# Uniform average of checkpoints (the 'model' state dicts), computed in fp32 and stored in each tensor's own dtype.
# usage: soup2.py <out.f16.pt> <in1.f16.pt> <in2.f16.pt> [...]
# Checks: identical key lists; non-float tensors equal (else the first one is kept and the key is reported); for a
# sample of float tensors, |soup - in1| / |in2 - in1| must be about 0.5 with two inputs (printed as CHECK lines).
import os, random, sys, time
import torch
out, *ins = sys.argv[1:]
assert len(ins) >= 2, 'need at least two checkpoints'
t0 = time.time()
cks = [torch.load(p, map_location='cpu', mmap=True, weights_only=False) for p in ins]
sds = [c['model'] for c in cks]
keys = list(sds[0])
assert all(list(sd) == keys for sd in sds[1:]), 'key lists differ'
new, nf, diff = {}, 0, []
for k in keys:
    v = sds[0][k]
    if torch.is_floating_point(v):
        acc = v.float().clone()
        for sd in sds[1:]:
            acc += sd[k].float()
        new[k] = (acc / len(sds)).to(v.dtype); nf += 1
    else:
        if not all(torch.equal(v, sd[k]) for sd in sds[1:]): diff.append(k)
        new[k] = v.clone()
fl = [k for k in keys if torch.is_floating_point(sds[0][k]) and sds[0][k].numel() > 1000]
for k in random.Random(0).sample(fl, min(6, len(fl))):
    a, b, s = (t.float() for t in (sds[0][k], sds[1][k], new[k]))
    print('CHECK', k, tuple(a.shape), 'ratio', round((s - a).norm().item() / max((b - a).norm().item(), 1e-12), 4), flush=True)
print('NONFLOAT_DIFFER', len(diff), diff[:5], flush=True)
meta = {kk: vv for kk, vv in cks[0].items() if kk != 'model'}
meta.update(model=new, soup_of=ins)
torch.save(meta, out + '.part'); os.replace(out + '.part', out)
print('SOUP_OK', nf, 'float tensors of', len(keys), 'keys;', 'top-level keys', sorted(meta), round(time.time() - t0), 's', flush=True)
