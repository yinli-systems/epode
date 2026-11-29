#!/usr/bin/env python3
"""Gate 1 (step-0 equivalence): x24q logits vs x24q + transplant branch with alpha = 0, for every arm file, on held-out text
(tok/heldout/*.jsonl, 7 domains x DOCS docs, first 1024 tokens; the same texts as saga_expand20b/check_step0.py).
Same Model12 module code as training (eager). Also runs every arm at alpha = 1 (the branch must actually change the output:
proves it is wired in) and reports the NLL there (an untrained branch at full strength).
usage: check_step0_transplant.py OUT.json ARM.pt [ARM.pt ...]
"""
import glob, json, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
import et_common as C
import transplant_train as TT

out_path, arm_paths = sys.argv[1], sys.argv[2:]
DOCS, SEQ = 8, 1024
t17, _ = C.tokenizers()
K, KF, backend = C.saga_setup()
seqs = {}
for f in sorted(glob.glob(C.R + '/tok/heldout/*.jsonl')):
    rows = []
    for _, l in zip(range(DOCS), open(f)):
        ids = [0] + t17.encode(json.loads(l)[:12000], add_special_tokens=False).ids[:SEQ - 1]
        if len(ids) >= 64:
            rows.append(ids)
    seqs[os.path.basename(f)[:-6]] = rows
model, c = C.load_saga()


@torch.no_grad()
def run():
    res = {}
    for dom, rows in seqs.items():
        outs = []
        for ids in rows:
            arr = np.zeros((1, 4096), dtype=np.int64); arr[0, :len(ids)] = ids
            with torch.autocast('cuda', dtype=torch.bfloat16):
                h = model.hidden(torch.from_numpy(arr).cuda(), backend.masks_from_cpu(arr, c))[0, :len(ids)]
            lg = F.linear(h.bfloat16(), model.head.weight.bfloat16()).float()
            outs.append(c.softcap * torch.tanh(lg / c.softcap))
        res[dom] = outs
    return res


def compare(A, B):
    n = nll_a = nll_b = kl = top1 = 0.; mx = 0.
    for dom in A:
        for ids, la, lb in zip(seqs[dom], A[dom], B[dom]):
            t = torch.tensor(ids[1:], device='cuda'); la, lb = la[:-1], lb[:-1]
            pa, pb = F.log_softmax(la, -1), F.log_softmax(lb, -1)
            nll_a += float(-pa.gather(1, t[:, None]).sum()); nll_b += float(-pb.gather(1, t[:, None]).sum())
            kl += float((pa.exp() * (pa - pb)).sum()); top1 += float((la.argmax(-1) == lb.argmax(-1)).sum())
            mx = max(mx, float((la - lb).abs().max())); n += len(t)
    return dict(tokens=int(n), nll_x24q=round(nll_a / n, 6), nll_other=round(nll_b / n, 6), kl=f'{kl / n:.3e}', top1=round(top1 / n, 6),
                max_abs_logit_diff=mx, bit_identical=mx == 0.)


t0 = time.time()
L0 = run(); L1 = run()
res = dict(rerun=compare(L0, L1), arms={})
for ap in arm_paths:
    arm = torch.load(ap, weights_only=False)
    blk = model.blocks[arm['layer']]; saga_moe = blk.ffn
    m = TT.install(model, arm); m.cuda()
    with torch.no_grad():
        m.alpha.zero_()
    A0 = run()
    with torch.no_grad():
        m.alpha.fill_(1.)
    A1 = run()
    blk.ffn = saga_moe                               # restore plain x24q for the next arm
    res['arms'][os.path.basename(ap)] = dict(alpha0=compare(L0, A0), alpha1=compare(L0, A1))
    print(os.path.basename(ap), json.dumps(res['arms'][os.path.basename(ap)]), flush=True)
res['seconds'] = round(time.time() - t0)
json.dump(res, open(out_path, 'w'), indent=1)
print('rerun', res['rerun'])
