import re, sys, collections
L = open('/opt/pretrain_next/dense1b_20261202/runs/main1b/train.log').read().split('\n')
i = [k for k, l in enumerate(L) if 'Self CUDA %' in l][0]
rows = []
for l in L[i + 2:]:
    if l.startswith('---') or not l.strip(): break
    name = l[:55].strip(); cols = re.split(r'\s{2,}', l[55:].strip())
    rows.append((name, cols))
def ms(s):
    return float(s[:-2]) / 1000 if s.endswith('ms') else float(s[:-2]) / 1e6 if s.endswith('us') else float(s[:-1])
tot = collections.Counter()
for n, c in rows:
    t = [x for x in re.split(r'\s+', ' '.join(c)) if re.match(r'^[\d.]+(ms|us|s)$', x)]
    if len(t) < 3: continue
    sc = ms(t[2])
    if n.startswith('## Call') or n.startswith('aten::') or n.startswith('Optimizer') or n in ('_bwd_0', '_fwd_0', '_LinearCE2', 'FlashAttnVarlenFunc', 'FlashAttnVarlenFuncBackward', 'record_param_comms', 'nccl:all_reduce'): continue
    k = 'gemm' if n.startswith('nvjet') else 'attn' if 'flash' in n else 'nccl' if 'nccl' in n else n
    tot[k] += sc
for k, v in tot.most_common(40): print(f'{v:8.3f}s  {k}')
