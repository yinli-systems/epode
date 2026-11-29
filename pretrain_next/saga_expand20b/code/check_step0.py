#!/usr/bin/env python3
"""Step-0 equivalence: logits of x24q vs the expanded model (expand_x24q.SPEC_D) on real held-out text.

Both models are built by the eval loader (bf16 weights, fp32 norms/router/bias, fused engine of fast_mc) and run on
the same packed sequences of /opt/keyframe-v12-20261106/tok/heldout/*.jsonl (documents the training mix never saw).
Reported per domain and overall: mean NLL of each model, max / mean |logit diff|, mean KL(x24q || expanded), top-1 agreement.
A second x24q pass (same model, rebuilt) gives the run-to-run noise floor of the fused kernels.
usage: check_step0.py --out ../results/step0_equiv.json [--docs 24] [--virtual expanded.json]"""
import argparse, glob, importlib.util, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, '/opt/keyframe-v12-20261106')
sp = importlib.util.spec_from_file_location('modeling_epode', os.path.join(os.environ.get('FASTMC_ENGINE', '/opt/pretrain_next/saga_expand20b/engine'), 'modeling_epode.py'))
me = importlib.util.module_from_spec(sp); sys.modules['modeling_epode'] = me; sp.loader.exec_module(me)
import numpy as np, torch
import torch.nn.functional as F
import expand_eval_build as B, lm_eval17
B.install(lm_eval17)
from tokenizers import Tokenizer

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--docs', type=int, default=8)
ap.add_argument('--virtual', default=os.path.join(HERE, 'virt_step0_D.json')); ap.add_argument('--seq', type=int, default=1024)
a = ap.parse_args()
R = '/opt/keyframe-v12-20261106'
tok = Tokenizer.from_file(R + '/tok17/bpe65536_r1.json')
seqs = {}
for f in sorted(glob.glob(R + '/tok/heldout/*.jsonl')):
    rows = []
    for _, l in zip(range(a.docs), open(f)):
        ids = [0] + tok.encode(json.loads(l)[:12000], add_special_tokens=False).ids[:a.seq - 1]
        if len(ids) >= 64:
            rows.append(ids)
    seqs[os.path.basename(f)[:-6]] = rows


@torch.no_grad()
def run(model):
    out = {}
    for dom, rows in seqs.items():
        res = []
        for ids in rows:
            x = torch.tensor([ids], device='cuda')
            lg = model(input_ids=x).logits[0].float()           # softcapped logits, (T, V)
            res.append(lg.cpu())
        out[dom] = res
    return out


def compare(A, Bm):
    rep, tot = {}, dict(n=0, nll_a=0., nll_b=0., kl=0., top1=0., maxdiff=0., sumdiff=0., cnt=0)
    for dom in A:
        d = dict(n=0, nll_a=0., nll_b=0., kl=0., top1=0., maxdiff=0., sumdiff=0., cnt=0)
        for ids, la, lb in zip(seqs[dom], A[dom], Bm[dom]):
            t = torch.tensor(ids[1:]); la, lb = la[:-1], lb[:-1]
            pa, pb = F.log_softmax(la, -1), F.log_softmax(lb, -1)
            d['nll_a'] += float(-pa.gather(1, t[:, None]).sum()); d['nll_b'] += float(-pb.gather(1, t[:, None]).sum())
            d['kl'] += float((pa.exp() * (pa - pb)).sum()); d['top1'] += float((la.argmax(-1) == lb.argmax(-1)).sum())
            diff = (la - lb).abs(); d['maxdiff'] = max(d['maxdiff'], float(diff.max())); d['sumdiff'] += float(diff.mean()) * len(t)
            d['n'] += len(t)
        for k in tot:
            tot[k] = max(tot[k], d[k]) if k == 'maxdiff' else tot[k] + d[k]
        rep[dom] = d
    def fin(d):
        n = d['n']
        return dict(tokens=n, nll_x24q=round(d['nll_a'] / n, 5), nll_other=round(d['nll_b'] / n, 5), kl=f"{d['kl'] / n:.3e}",
                    top1_agree=round(d['top1'] / n, 5), max_abs_logit_diff=round(d['maxdiff'], 4), mean_abs_logit_diff=f"{d['sumdiff'] / n:.3e}")
    return {**{k: fin(v) for k, v in rep.items()}, 'ALL': fin(tot)}


t0 = time.time()
m = B._orig('/opt/saga_import/x24q/x24q.f16.pt', R + '/kf7b65_cfg.json').eval()
L0 = run(m); del m; torch.cuda.empty_cache()
m = B._orig('/opt/saga_import/x24q/x24q.f16.pt', R + '/kf7b65_cfg.json').eval()
L1 = run(m); del m; torch.cuda.empty_cache()
m = B.build_direct(a.virtual, None)
nexp = m.config.n_exp
L2 = run(m); peak = torch.cuda.max_memory_allocated() / 2**30
res = dict(virtual=json.load(open(a.virtual)), n_exp=nexp, seq=a.seq, docs_per_domain=a.docs, seconds=round(time.time() - t0),
           peak_gib=round(peak, 1), x24q_vs_x24q_rerun=compare(L0, L1), x24q_vs_expanded=compare(L0, L2))
json.dump(res, open(a.out, 'w'), indent=1)
print(json.dumps(dict(noise=res['x24q_vs_x24q_rerun']['ALL'], expanded=res['x24q_vs_expanded']['ALL'])), flush=True)
