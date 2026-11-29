#!/usr/bin/env python3
"""Held-out BPB of trained transplant branches and their knock-out variants (why does a branch help or not?).

Same held-out metric as the trainer's val (tok/heldout, 7 domains x 150 docs, first 6000 chars, eval_kf12.logprobs, clean BPB
without the docs that overlap the reels), same Model12 module code (eager here, so the absolute numbers can differ from the
trainer's compiled val in the 4th decimal; every variant below is measured in this one script, so they compare with each other).
Variants per trained branch (ckpt/{run}_branch.pt + its arm file):
  trained          : as trained
  alpha0           : alpha = 0 (must equal x24q)
  swap_random      : transplanted expert weights replaced by random experts of the same per-matrix RMS, everything else as trained
                     (if Qwen's knowledge is used, this should hurt much more than for an arm whose experts are random already)
  gate_shuffle     : the branch gate weights permuted across tokens (keeps the gate statistics, breaks which token gets which experts)
  win_init         : W_in / b_in reset to the arm's initial value, the rest trained (did training move the input map much?)
usage: eval_branch.py OUT.json RUN [RUN ...]       (RUN = run name under runs/, branch file ckpt/RUN_branch.pt)
also writes OUT_perdoc.npz: per-document log-probs of x24q and of every trained branch (paired_compare.py uses them)
"""
import glob, json, math, os, sys, time
import numpy as np, torch
import et_common as C
import transplant_train as TT

out_path, runs = sys.argv[1], sys.argv[2:]
K, KF, backend = C.saga_setup()
import eval_kf12 as E
t17, _ = C.tokenizers()
excl = {d: set(v['exclude_over_10pct']) for d, v in json.load(open('/opt/pretrain_next/saga_expand20b/results/heldout_overlap_v2.json'))['domains'].items()}
vsegs = {}
for f in sorted(glob.glob(C.R + '/tok/heldout/*.jsonl')):
    texts = [json.loads(l)[:6000] for _, l in zip(range(150), open(f))]
    dom = os.path.basename(f)[:-6]
    vsegs[dom] = ([(i, [0] + t17.encode(t, add_special_tokens=False).ids[:E.SEQ - 2], 1) for i, t in enumerate(texts)], [len(t.encode()) for t in texts])
model, c = C.load_saga()


LPS = {}                                           # name -> {domain: per-doc log-prob} (for paired doc-level comparisons)


@torch.no_grad()
def bpb(name=None):
    res, clean = {}, {}
    for d, (sg, nb) in vsegs.items():
        lp = E.logprobs(model, c, sg)
        if name:
            LPS.setdefault(name, {})[d] = lp
        res[d] = float(-lp.sum() / math.log(2) / sum(nb))
        keep = [i for i in range(len(lp)) if i not in excl.get(d, set())]
        clean[d] = float(-lp[keep].sum() / math.log(2) / sum(nb[i] for i in keep))
    return dict(mean=round(sum(res.values()) / len(res), 5), clean_mean=round(sum(clean.values()) / len(clean), 5), bpb={k: round(v, 5) for k, v in res.items()})


t0 = time.time()
out = dict(x24q=bpb('x24q'), runs={})
print('x24q', out['x24q'], flush=True)
for run in runs:
    br = torch.load(f'{C.W}/ckpt/{run}_branch.pt', weights_only=False)
    arm = torch.load(br['arm'], weights_only=False)
    blk = model.blocks[arm['layer']]; saga_moe = blk.ffn
    m = TT.install(model, arm).cuda()
    tr = br['trainable']
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n in tr:
                p.copy_(tr[n].to(p.dtype))
    missing = [n for n, p in m.named_parameters() if not n.startswith('saga.') and n not in tr]
    if missing:
        raise SystemExit(f'branch file lacks {missing}')
    r = dict(alpha=float(m.alpha), kind=arm['kind'])
    r['trained'] = bpb(run)
    a_ = float(m.alpha)
    with torch.no_grad():
        m.alpha.zero_()
    r['alpha0'] = bpb()
    with torch.no_grad():
        m.alpha.fill_(a_)
    if m.mode != 'none':
        w13, w2 = m.w13.clone(), m.w2.clone()
        g = torch.Generator(device='cuda').manual_seed(4242)
        with torch.no_grad():
            r13 = w13.float().view(m.n, -1).pow(2).mean(1).sqrt()
            m.w13.copy_((torch.randn(w13.shape, device='cuda', generator=g) * (r13.view(-1, 1, 1) if m.sparse else r13.repeat_interleave(2 * m.h).unsqueeze(1))).bfloat16())
            # w2 is (d, n*h): per-expert column blocks
            if m.sparse:                                   # (n, d, h) layout
                w2r = torch.randn(w2.shape, device='cuda', generator=g) * w2.float().view(m.n, -1).pow(2).mean(1).sqrt().view(-1, 1, 1)
            else:
                w2r = torch.randn(w2.shape, device='cuda', generator=g) * w2.float().view(w2.shape[0], m.n, m.h).pow(2).mean((0, 2)).sqrt().repeat_interleave(m.h).unsqueeze(0)
            m.w2.copy_(w2r.bfloat16())
        r['swap_random'] = bpb()
        with torch.no_grad():
            m.w13.copy_(w13); m.w2.copy_(w2)
        orig_gates = m.gates

        def shuffled(u, _g=orig_gates):
            gg = _g(u)
            return gg[torch.randperm(gg.shape[0], device=gg.device)]
        m.gates = shuffled
        r['gate_shuffle'] = bpb()
        m.gates = orig_gates
    Wi, bi = m.W_in.detach().clone(), m.b_in.detach().clone()
    with torch.no_grad():
        m.W_in.copy_(arm['W_in'].cuda()); m.b_in.copy_(arm['b_in'].cuda())
    r['win_init'] = bpb()
    r['W_in_cos_to_init'] = round(float(torch.nn.functional.cosine_similarity(Wi.flatten(), arm['W_in'].cuda().flatten(), 0)), 5)
    with torch.no_grad():
        m.W_in.copy_(Wi); m.b_in.copy_(bi)
    blk.ffn = saga_moe
    out['runs'][run] = r
    print(run, json.dumps({k: (v['mean'] if isinstance(v, dict) else v) for k, v in r.items()}), round(time.time() - t0), flush=True)
json.dump(out, open(out_path, 'w'), indent=1)
np.savez(out_path[:-5] + '_perdoc.npz', **{f'{n}|{d}': v for n, dd in LPS.items() for d, v in dd.items()},
         **{f'bytes|{d}': np.array(nb) for d, (sg, nb) in vsegs.items()})
