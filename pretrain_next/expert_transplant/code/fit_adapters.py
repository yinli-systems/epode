#!/usr/bin/env python3
"""Step 2: adapter fits, alignment quality, functional probe, expert choice, and the arm files of the training probe.

Inputs: $W/data/saga_s{Ls}.pt + $W/data/qwen_q{Lq}.pt (extract_pairs.py), $W/data/qwen_l{Lq}_moe.pt, $W/results/qwen_l{Lq}_expert_value.json.
Splits: fit = 'fit' documents of en/code/math minus every 4th document (-> 'val', used only to pick the ridge lambda);
        scores on the 'eval' documents of each group (en / code / math / zh), never seen by any fit.

A. W_in : Saga normalised MoE input  -> Qwen normalised MoE input.  ridge (lambda by val), scaled orthogonal Procrustes,
          identity, random orthogonal (scaled like Procrustes). Also: does the mapped input route like Qwen? (top-8 overlap of
          Qwen's router on W_in x vs on the real Qwen input.)
B. W_out: Qwen residual stream at the MoE -> Saga residual stream at the MoE (the change of basis applied to the expert
          output). ridge / Procrustes / identity / random; plus how well W_out . (Qwen MoE output) predicts Saga's MoE output.
C. Functional probe (no training of the model): ridge-predict Saga's MoE output from [Saga input] alone vs [Saga input,
   features F], F = (i) Qwen's real MoE output, (ii) the 8 transplanted Qwen experts run on W_in x (what the branch can see),
   (iii) 8 random experts of the same shape on W_in x, (iv) Saga's own 6 duplicated experts on x. Delta R^2 on eval docs says
   whether Qwen's expert computation carries information about what Saga's layer computes beyond random features.
D. Expert choice: the 8 Qwen experts with the largest mean ablation damage to Qwen's own NLL on en/code/math (candidates =
   top-32 by routing mass). Saga's 6 experts for arm D: largest mean weighted output energy on the same text.
E. Arm files ($W/data/arm_{T,Traw,R,D,C}_L{Ls}q{Lq}_s{seed}.pt): every branch scaled so that its RMS at alpha = 1 equals arm T's (whose
   scale comes from the fitted maps), so alpha means the same thing in every arm. [changed after the first fit: the ridge W_out
   shrinks (branch RMS only 0.067 x Saga's MoE output at alpha = 1), so every arm, T included, is now scaled to branch RMS =
   BRANCH_SCALE x Saga's MoE-output RMS at alpha = 1 (default 1); only a scalar on W_out, the direction of the fit is kept]
usage: fit_adapters.py LS LQ [seeds, default 17,18]
out: $W/results/alignment_s{Ls}_q{Lq}.json
"""
import json, os, sys, time
import torch
import torch.nn.functional as F
import et_common as C

Ls, Lq = int(sys.argv[1]), int(sys.argv[2])
SEEDS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '17,18').split(',')]
N_Q, N_S = int(os.environ.get('N_Q', '8')), int(os.environ.get('N_S', '6'))     # N_Q=128: the whole Qwen MoE layer
t0 = time.time()
P = {**torch.load(f'{C.W}/data/saga_s{Ls}.pt', weights_only=False), **torch.load(f'{C.W}/data/qwen_q{Lq}.pt', weights_only=False)}
moe = torch.load(f'{C.W}/data/qwen_l{Lq}_moe.pt', weights_only=False)
val = json.load(open(f'{C.W}/results/qwen_l{Lq}_expert_value.json'))
G = ['en', 'code', 'math', 'zh']
grp, ev, doc = P['group'].long(), P['split'], P['doc'].long()
fit = (grp < 3) & ~ev & (doc % 4 != 0)
vsel = (grp < 3) & ~ev & (doc % 4 == 0)
evsel = {g: (grp == i) & ev for i, g in enumerate(G)}
evsel['en+code+math'] = (grp < 3) & ev
cu = lambda k, m: P[k][m].cuda().float()
res = dict(Ls=Ls, Lq=Lq, n_fit=int(fit.sum()), n_val=int(vsel.sum()), n_eval={g: int(m.sum()) for g, m in evsel.items()})
print(res, flush=True)


def best_ridge(xk, yk):
    best = None
    for lam in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        Wm, b = C.ridge(cu(xk, fit), cu(yk, fit), lam)
        sc = C.fit_scores(cu(xk, vsel) @ Wm.T + b, cu(yk, vsel))['r2']
        if best is None or sc > best[0]:
            best = (sc, lam, Wm, b)
    return best


def rand_orth(d, seed, scale):
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).float().cuda() * scale


def score_map(name, Wm, b, xk, yk):
    return {g: C.fit_scores(cu(xk, m) @ Wm.T + b, cu(yk, m)) for g, m in evsel.items()}


d = P['saga_x'].shape[1]
eye = torch.eye(d, device='cuda')
zero = torch.zeros(d, device='cuda')
# ---------------- A. W_in
r2v, lam_in, Win_r, bin_r = best_ridge('saga_x', 'qwen_x')
Win_p, bin_p = C.procrustes(cu('saga_x', fit), cu('qwen_x', fit))
s_in = Win_p.norm() / d ** .5
res['W_in'] = dict(lambda_rel=lam_in, val_r2=r2v,
                   ridge=score_map('ridge', Win_r, bin_r, 'saga_x', 'qwen_x'), procrustes=score_map('p', Win_p, bin_p, 'saga_x', 'qwen_x'),
                   identity=score_map('i', eye, zero, 'saga_x', 'qwen_x'), random_orth=score_map('r', rand_orth(d, 1, float(s_in)), zero, 'saga_x', 'qwen_x'))
gate = moe['gate'].cuda().float()


def top8(x):
    return F.softmax(x @ gate.T, -1).topk(8, -1).indices


def overlap(a, b):
    return float((a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).float().mean())


res['W_in']['router_top8_overlap'] = {}
for g, m in evsel.items():
    tq_ = top8(cu('qwen_x', m))
    res['W_in']['router_top8_overlap'][g] = dict(ridge=round(overlap(top8(cu('saga_x', m) @ Win_r.T + bin_r), tq_), 4),
                                                 procrustes=round(overlap(top8(cu('saga_x', m) @ Win_p.T + bin_p), tq_), 4),
                                                 random=round(overlap(top8(cu('saga_x', m) @ rand_orth(d, 1, float(s_in)).T), tq_), 4),
                                                 chance=round(8 / 128, 4))
print('W_in', json.dumps(res['W_in']['ridge']), json.dumps(res['W_in']['router_top8_overlap']), round(time.time() - t0), flush=True)
# ---------------- B. W_out
r2o, lam_out, Wout_r, bout_r = best_ridge('qwen_r', 'saga_r')
Wout_p, bout_p = C.procrustes(cu('qwen_r', fit), cu('saga_r', fit))
s_out = Wout_p.norm() / d ** .5
res['W_out'] = dict(lambda_rel=lam_out, val_r2=r2o, ridge=score_map('r', Wout_r, bout_r, 'qwen_r', 'saga_r'),
                    procrustes=score_map('p', Wout_p, bout_p, 'qwen_r', 'saga_r'), identity=score_map('i', eye, zero, 'qwen_r', 'saga_r'),
                    random_orth=score_map('r', rand_orth(d, 2, float(s_out)), zero, 'qwen_r', 'saga_r'))
# W_out applied to Qwen's MoE output vs Saga's MoE output (no bias: a map of deltas)
res['W_out']['moe_out_vs_saga_moe_out'] = {g: dict(ridge_map=C.fit_scores(cu('qwen_o', m) @ Wout_r.T, cu('saga_o', m)),
                                                    direct_ridge_fit=None) for g, m in evsel.items()}
r2d, lam_d, Wd, bd = best_ridge('qwen_o', 'saga_o')
for g, m in evsel.items():
    res['W_out']['moe_out_vs_saga_moe_out'][g]['direct_ridge_fit'] = C.fit_scores(cu('qwen_o', m) @ Wd.T + bd, cu('saga_o', m))
print('W_out', json.dumps(res['W_out']['ridge']), round(time.time() - t0), flush=True)

# ---------------- D. expert choice
abl = val['ablation']['delta']
SEL = os.environ.get('SEL', 'mass')        # mass (default): single-expert ablation deltas were below their noise floor
if SEL == 'ablation':
    q_sel = [int(e) for e in sorted(abl, key=lambda e: -sum(abl[e][g] for g in ('en', 'code', 'math')))[:N_Q]]
else:
    m3 = [sum(val['mass'][g][e] for g in ('en', 'code', 'math')) for e in range(128)]
    q_sel = sorted(range(128), key=lambda e: -m3[e])[:N_Q]
TAG = os.environ.get('TAG', '')
mass = {g: [val['mass'][g][e] for e in q_sel] for g in G}
import expand_x24q as X
sd = torch.load(X.X24Q, map_location='cpu', mmap=True, weights_only=False)['model']
pre = f'blocks.{Ls}.ffn.'
s_router, s_bias = sd[pre + 'router'].float().cuda(), sd[pre + 'bias'].float().cuda()
s_w13, s_w2 = sd[pre + 'w13'].bfloat16().cuda(), sd[pre + 'w2'].bfloat16().cuda()   # (44, 2048, 2048), (44, 2048, 1024)
xs = cu('saga_x', fit)[::4]
sc = torch.sigmoid(xs @ s_router.T); ti = torch.topk(sc + s_bias, 4, -1).indices
tv = sc.gather(-1, ti); tv = tv / tv.sum(-1, keepdim=True)
wfull = torch.zeros_like(sc).scatter_(1, ti, tv)
s_energy = torch.zeros(44, device='cuda')
for e in range(44):
    m = wfull[:, e] > 0
    h = xs[m].bfloat16() @ s_w13[e].T; a, b = h.chunk(2, -1)
    s_energy[e] = ((F.silu(a) * b) @ s_w2[e].T).float().pow(2).sum(-1).mul(wfull[m, e].pow(2)).sum() / len(xs)
s_sel = s_energy.argsort(descending=True)[:N_S].tolist()
res['experts'] = dict(qwen_selected=q_sel, qwen_criterion=SEL + (': top-8 mean renormalised routing weight on en/code/math' if SEL == 'mass' else ': top-8 single-expert ablation damage'),
                      qwen_ablation={e: abl.get(str(e)) for e in q_sel}, qwen_mass=mass,
                      qwen_mass_share_selected={g: round(sum(mass[g]) / 8, 4) for g in G},     # share of Qwen's routing weight at this layer
                      qwen_top8_joint_ablation=val['ablation'].get('top8_joint_delta'), qwen_top8_by_ablation=val['ablation'].get('top8_by_ablation'),
                      saga_selected=s_sel, saga_energy=[round(float(v), 4) for v in s_energy[s_sel]],
                      saga_mass=[round(float(wfull[:, e].mean()), 4) for e in s_sel])
print('experts', q_sel, s_sel, flush=True)

q_w13 = moe['w13'][q_sel].cuda(); q_w2 = moe['w2'][q_sel].cuda()                     # (8, 1536, 2048), (8, 2048, 768)


def rand_like_experts(w13, w2, seed):
    g = torch.Generator().manual_seed(seed)
    r13 = torch.randn(w13.shape, generator=g) * w13.float().pow(2).mean(dim=(1, 2), keepdim=True).sqrt().cpu()
    r2 = torch.randn(w2.shape, generator=g) * w2.float().pow(2).mean(dim=(1, 2), keepdim=True).sqrt().cpu()
    return r13.bfloat16().cuda(), r2.bfloat16().cuda()


def qwen_gate_w(u, sel):
    p = F.softmax(u.float() @ gate.T, -1); tv, ti = p.topk(8, -1)
    ps = p[:, sel]
    return torch.where(ps >= tv[:, -1:], ps / tv.sum(-1, keepdim=True), torch.zeros_like(ps))


def saga_gate_w(u, sel):
    sc = torch.sigmoid(u.float() @ s_router.T); ti = torch.topk(sc + s_bias, 4, -1).indices
    tv = sc.gather(-1, ti); ch = torch.zeros_like(sc, dtype=torch.bool).scatter_(1, ti, True)
    ss = sc[:, sel]
    return torch.where(ch[:, sel], ss / tv.sum(-1, keepdim=True), torch.zeros_like(ss))


def experts_out(u, w13, w2, g):
    """sum_j g_j E_j(u), u (N, d)."""
    out = torch.zeros(u.shape[0], w2.shape[1], device='cuda')
    for j in range(w13.shape[0]):
        h = u.bfloat16() @ w13[j].T; a, b = h.chunk(2, -1)
        out += ((F.silu(a) * b) @ w2[j].T).float() * g[:, j:j + 1]
    return out


# ---------------- C. functional probe
def feats(kind, m, seed=0):
    x = cu('saga_x', m)
    if kind == 'qwen_real':
        return cu('qwen_o', m)
    u = x @ Win_r.T + bin_r
    if kind == 'qwen8_on_Win_x':
        return experts_out(u, q_w13, q_w2, qwen_gate_w(u, q_sel))
    if kind == 'qwen_all_on_Win_x':
        return experts_out(u, moe['w13'].cuda(), moe['w2'].cuda(), qwen_gate_w(u, list(range(128))))
    if kind == 'random8_on_Win_x':
        r13, r2 = rand_like_experts(q_w13, q_w2, 1000 + seed)
        return experts_out(u, r13, r2, qwen_gate_w(u, q_sel))
    if kind == 'saga6_dup':
        return experts_out(x, s_w13[s_sel], s_w2[s_sel], saga_gate_w(x, s_sel))
    raise KeyError(kind)


fsub = fit.clone(); fsub[fit.nonzero()[1::2, 0]] = False          # half of the fit positions (memory)
base_W, base_b = C.ridge(cu('saga_x', fsub), cu('saga_o', fsub), 1e-3)
probe = {'saga_x_only': {g: C.fit_scores(cu('saga_x', m) @ base_W.T + base_b, cu('saga_o', m))['r2'] for g, m in evsel.items()}}
for kind in (() if os.environ.get('SKIP_PROBE') else ('qwen_real', 'qwen8_on_Win_x', 'qwen_all_on_Win_x', 'random8_on_Win_x', 'saga6_dup')):
    Xf = torch.cat([cu('saga_x', fsub), feats(kind, fsub)], 1)
    Wf, bf = C.ridge(Xf, cu('saga_o', fsub), 1e-3); del Xf
    probe[kind] = {}
    for g, m in evsel.items():
        Xe = torch.cat([cu('saga_x', m), feats(kind, m)], 1)
        probe[kind][g] = round(C.fit_scores(Xe @ Wf.T + bf, cu('saga_o', m))['r2'] - probe['saga_x_only'][g], 4)
    print('probe', kind, probe[kind], round(time.time() - t0), flush=True)
res['functional_probe'] = dict(target='Saga MoE output at Ls (eval docs)', base_r2=probe['saga_x_only'],
                               delta_r2={k: v for k, v in probe.items() if k != 'saga_x_only'})

# ---------------- E. arms
xf = cu('saga_x', fit)[::8]
ut = xf @ Win_r.T + bin_r
bT = experts_out(ut, q_w13, q_w2, qwen_gate_w(ut, q_sel)) @ Wout_r.T
rms_T = float(bT.pow(2).mean().sqrt())
rms_saga = float(cu('saga_o', fit)[::8].pow(2).mean().sqrt())
res['scale'] = dict(branch_scale=float(os.environ.get('BRANCH_SCALE', '1')), branch_T_rms_at_alpha1_unscaled=round(rms_T, 4), saga_moe_out_rms=round(rms_saga, 4), ratio=round(rms_T / rms_saga, 4),
                    tok_any_T=round(float((qwen_gate_w(ut, q_sel) > 0).any(-1).float().mean()), 4))


TARGET = rms_saga * float(os.environ.get('BRANCH_SCALE', '1'))   # branch RMS at alpha = 1 (every arm): Saga's MoE-output RMS


def scaled(Wout, branch_out):
    return Wout * (TARGET / float(branch_out.pow(2).mean().sqrt()))


qgate = dict(mode='qwen', rows_all=moe['gate'].float(), sel=q_sel, top_k=8)
sgate = dict(mode='saga', rows_all=s_router.cpu(), bias=s_bias.cpu(), sel=s_sel, top_k=4)
arms_meta = {}
for seed in SEEDS:
    arms = {}
    arms['T'] = dict(kind='T', W_in=Win_r, b_in=bin_r, W_out=scaled(Wout_r, bT), gate=qgate, w13=q_w13, w2=q_w2, note='Qwen experts + ridge adapters')
    Wi = rand_orth(d, 10 + seed, float(s_in)); Wo0 = rand_orth(d, 20 + seed, float(s_out))
    u = xf @ Wi.T
    arms['Traw'] = dict(kind='Traw', W_in=Wi, b_in=zero, W_out=scaled(Wo0, experts_out(u, q_w13, q_w2, qwen_gate_w(u, q_sel)) @ Wo0.T),
                        gate=qgate, w13=q_w13, w2=q_w2, note='Qwen experts + random orthogonal adapters (scaled like Procrustes)')
    r13, r2 = rand_like_experts(q_w13, q_w2, 1000 + seed)
    arms['R'] = dict(kind='R', W_in=Win_r, b_in=bin_r, W_out=scaled(Wout_r, experts_out(ut, r13, r2, qwen_gate_w(ut, q_sel)) @ Wout_r.T),
                     gate=qgate, w13=r13, w2=r2, note='random experts (per-matrix RMS of the Qwen experts) + the ridge adapters + Qwen router rows')
    arms['D'] = dict(kind='D', W_in=eye, b_in=zero, W_out=scaled(eye, experts_out(xf, s_w13[s_sel], s_w2[s_sel], saga_gate_w(xf, s_sel))),
                     gate=sgate, w13=s_w13[s_sel], w2=s_w2[s_sel], note='Saga own 6 experts duplicated (same hidden units as 8 Qwen experts), identity adapters')
    arms['C'] = dict(kind='C', W_in=Win_r, b_in=bin_r, W_out=scaled(Wout_r, ut @ Wout_r.T), gate=dict(mode='none'), w13=None, w2=None,
                     note='no experts: linear branch alpha * W_out (W_in x + b_in)')
    for k, a in arms.items():
        a = {kk: (v.cpu() if torch.is_tensor(v) else v) for kk, v in a.items()}
        a['layer'] = Ls; a['qwen_layer'] = Lq; a['seed'] = seed
        torch.save(a, f'{C.W}/data/arm_{k}{TAG}_L{Ls}q{Lq}_s{seed}.pt')
        arms_meta[f'{k}{TAG}_L{Ls}q{Lq}_s{seed}'] = dict(note=a['note'], W_out_fro=round(float(a['W_out'].norm()), 3), W_in_fro=round(float(a['W_in'].norm()), 3))
res['arms'] = arms_meta
res['seconds'] = round(time.time() - t0)
json.dump(res, open(f'{C.W}/results/alignment{TAG}_s{Ls}_q{Lq}.json', 'w'), indent=1)
print('done', res['seconds'], json.dumps(res['scale']))
