#!/usr/bin/env python3
"""Tables (CSV) and figures (PNG) from diag_layers.py output. CPU only.
usage: analyze_diag.py ../results/diag_x24q.pt --figs ../figs --csv ../results"""
import argparse, json, math, os
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

ap = argparse.ArgumentParser(); ap.add_argument('diag'); ap.add_argument('--figs', required=True); ap.add_argument('--csv', required=True)
ap.add_argument('--tag', default='x24q')
a = ap.parse_args(); os.makedirs(a.figs, exist_ok=True); os.makedirs(a.csv, exist_ok=True)
R = torch.load(a.diag, weights_only=False)
cfg = R['cfg']; L = cfg['L']; NS = 2 * L + 1; moe = cfg['moe_layers']; NM = len(moe); glob_ = set(cfg['global_layers'])
doms = list(R['acc']); B_ALL = -1
BN = ['pos 1-63', 'pos 64-511', 'pos 512-1023', 'pos 1024+', 'all']
ltype = lambda l: ('dense' if l not in moe else 'moe') + '/' + ('global' if l in glob_ else 'local')
TAG = a.tag


def mean_over(dname, key, b=B_ALL):
    A = R['acc'][dname]; n = A['n'][b].item()
    if n == 0:
        return np.full(A[key][b].shape, np.nan)
    return (A[key][b] / n).numpy()


def avg_dom(key, b=B_ALL, ds=None):
    ds = ds or doms
    return np.nanmean([mean_over(d, key, b) for d in ds], 0)


out = {}
cos = avg_dom('cos'); ang = avg_dom('ang')
last = np.mean([(R['acc'][d]['last_cos'] / R['acc'][d]['n_last']).numpy() for d in doms], 0)
BI_attn = np.array([1 - cos[2 * l, 2 * l + 1] for l in range(L)])
BI_ffn = np.array([1 - cos[2 * l + 1, 2 * l + 2] for l in range(L)])
BI_layer = np.array([1 - cos[2 * l, 2 * l + 2] for l in range(L)])
angN = {n: np.array([ang[2 * l, 2 * (l + n)] if l + n <= L else np.nan for l in range(L)]) for n in range(1, 9)}
angN_last = {n: np.array([math.acos(max(-1, min(1, last[2 * l, 2 * (l + n)]))) / math.pi if l + n <= L else np.nan for l in range(L)]) for n in range(1, 9)}
rel = {k: avg_dom('rel_' + k) for k in ('attn', 'ffn', 'routed', 'shared')}
crs = avg_dom('cos_routed_shared')
norm = avg_dom('norm')
lens = {k: avg_dom(k) for k in ('lens_kl', 'lens_top1', 'tuned_kl', 'tuned_top1')}
cka_all = R['cka']['ALL']
ckaS = cka_all['states'].numpy(); ckaA = cka_all['attn'].numpy(); ckaF = cka_all['ffn'].numpy(); ckaG = cka_all['gate'].numpy()
cka_io = np.array([ckaS[2 * l, 2 * l + 2] for l in range(L)])

# routing similarity between MoE layers
co1 = R['co_1'].numpy(); cok = R['co_k'].numpy()
def nmi(J):
    P = J / J.sum(); pa = P.sum(1); pb = P.sum(0)
    nz = P > 0
    mi = (P[nz] * np.log(P[nz] / np.outer(pa, pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum(); hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return mi / math.sqrt(ha * hb)
NMI = np.zeros((NM, NM)); MATCH = np.zeros((NM, NM)); MATCH_IND = np.zeros((NM, NM))
for i in range(NM):
    for j in range(NM):
        NMI[i, j] = nmi(co1[i, j])
        Ck = cok[i, j]; tot = np.trace(cok[i, i])          # = tokens * k
        r, c = linear_sum_assignment(-Ck); MATCH[i, j] = Ck[r, c].sum() / tot
        ind = np.outer(np.diag(cok[i, i]), np.diag(cok[j, j])) / (tot / 4)   # independent routing with the same loads
        r, c = linear_sum_assignment(-ind); MATCH_IND[i, j] = ind[r, c].sum() / tot

# principal output subspaces: share of layer m's output energy inside layer l's top-r subspace
def subspace(kind, r=64):
    ev = R['eig'][kind]['val'].numpy(); U = R['eig'][kind]['vec'].numpy()           # (L, d) desc, (L, d, 256)
    n = U.shape[0]; S = np.full((n, n), np.nan)
    for l in range(n):
        if ev[l].sum() <= 0:
            continue
        Ul = U[l, :, :r]
        for m in range(n):
            if ev[m].sum() <= 0:
                continue
            proj = ((Ul.T @ U[m]) ** 2).sum(0)                                         # (256,)
            S[l, m] = float((proj * ev[m, :256]).sum() / ev[m].sum())
    return S, ev
SUB = {k: subspace(k) for k in ('attn', 'ffn', 'routed', 'shared')}

# ---------------- per-layer table ----------------
rows = []
for l in range(L):
    j = moe.index(l) if l in moe else None
    nxt = j is not None and j + 1 < NM
    rows.append(dict(layer=l, type=ltype(l), BI_attn=BI_attn[l], BI_ffn=BI_ffn[l], BI_layer=BI_layer[l], ang1=angN[1][l], ang1_last=angN_last[1][l],
                     ang2=angN[2][l], ang4=angN[4][l], rel_attn=rel['attn'][l], rel_ffn=rel['ffn'][l], rel_routed=rel['routed'][l], rel_shared=rel['shared'][l],
                     cos_routed_shared=crs[l], norm_in=norm[2 * l], norm_out=norm[2 * l + 2], cka_in_out=cka_io[l],
                     cka_attn_next=ckaA[l, l + 1] if l + 1 < L else np.nan, cka_ffn_next=ckaF[l, l + 1] if l + 1 < L else np.nan,
                     lens_kl_in=lens['lens_kl'][2 * l], lens_kl_out=lens['lens_kl'][2 * l + 2], tuned_kl_in=lens['tuned_kl'][2 * l], tuned_kl_out=lens['tuned_kl'][2 * l + 2],
                     tuned_kl_drop=lens['tuned_kl'][2 * l] - lens['tuned_kl'][2 * l + 2],
                     route_nmi_next=NMI[j, j + 1] if nxt else np.nan, route_match_next=MATCH[j, j + 1] if nxt else np.nan,
                     route_match_ind_next=MATCH_IND[j, j + 1] if nxt else np.nan,
                     ffn_subspace_next=SUB['ffn'][0][l, l + 1] if l + 1 < L else np.nan, attn_subspace_next=SUB['attn'][0][l, l + 1] if l + 1 < L else np.nan,
                     **{f'BI_layer_{d}': 1 - mean_over(d, 'cos')[2 * l, 2 * l + 2] for d in doms},
                     **{f'BI_layer_{BN[b].replace(" ", "")}': 1 - avg_dom('cos', b)[2 * l, 2 * l + 2] for b in range(4)}))
keys = list(rows[0])
with open(f'{a.csv}/diag_{TAG}_per_layer.csv', 'w') as f:
    f.write(','.join(keys) + '\n')
    for r in rows:
        f.write(','.join(str(round(r[k], 5)) if isinstance(r[k], (float, np.floating)) else str(r[k]) for k in keys) + '\n')
with open(f'{a.csv}/diag_{TAG}_angular_blocks.csv', 'w') as f:
    f.write('n,' + ','.join(f'l{l}' for l in range(L)) + '\n')
    for n in range(1, 9):
        f.write(f'{n},' + ','.join('' if np.isnan(x) else f'{x:.5f}' for x in angN[n]) + '\n')
for nm, Mx, lab in (('cka_states', ckaS, [f's{i}' for i in range(NS)]), ('cka_attn_updates', ckaA, [f'l{i}' for i in range(L)]),
                    ('cka_ffn_updates', ckaF, [f'l{i}' for i in range(L)]), ('cka_router_scores', ckaG, [f'l{i}' for i in moe]),
                    ('route_nmi_top1', NMI, [f'l{i}' for i in moe]), ('route_match_topk', MATCH, [f'l{i}' for i in moe]),
                    ('ffn_subspace', SUB['ffn'][0], [f'l{i}' for i in range(L)]), ('attn_subspace', SUB['attn'][0], [f'l{i}' for i in range(L)])):
    with open(f'{a.csv}/diag_{TAG}_{nm}.csv', 'w') as f:
        f.write(',' + ','.join(lab) + '\n')
        for i, rr in enumerate(Mx):
            f.write(lab[i] + ',' + ','.join(f'{x:.4f}' for x in rr) + '\n')

# rankings: which layers look redundant by each criterion (top-6 most redundant)
crit = {'BI_layer (low)': BI_layer, 'BI_attn (low)': BI_attn, 'BI_ffn (low)': BI_ffn, 'ang1 all-token (low)': angN[1], 'ang1 last-token (low)': angN_last[1],
        'rel_update layer (low)': rel['attn'] + rel['ffn'], 'CKA(in,out) (high)': -cka_io, 'tuned-lens KL drop (low)': lens['tuned_kl'][0:-1:2] - lens['tuned_kl'][2::2]}
rank = {k: [int(i) for i in np.argsort(v)[:6]] for k, v in crit.items()}
agree = {}
ks = list(crit)
for i in range(len(ks)):
    for j in range(i + 1, len(ks)):
        agree[f'{ks[i]} ~ {ks[j]}'] = round(float(spearmanr(crit[ks[i]], crit[ks[j]]).correlation), 3)
best_block = {n: dict(start=int(np.nanargmin(angN[n])), ang=round(float(np.nanmin(angN[n])), 4),
                      start_last=int(np.nanargmin(angN_last[n])), ang_last=round(float(np.nanmin(angN_last[n])), 4)) for n in range(1, 9)}
summary = dict(sanity=R['sanity'], redundant_by_criterion=rank, spearman_between_criteria=agree, best_block_by_angular=best_block,
               BI_layer=[round(float(x), 4) for x in BI_layer], BI_attn=[round(float(x), 4) for x in BI_attn], BI_ffn=[round(float(x), 4) for x in BI_ffn],
               ang1=[round(float(x), 4) for x in angN[1]], cka_in_out=[round(float(x), 4) for x in cka_io],
               lens_kl_layer_out=[round(float(lens['lens_kl'][2 * l + 2]), 3) for l in range(L)], tuned_kl_layer_out=[round(float(lens['tuned_kl'][2 * l + 2]), 3) for l in range(L)],
               route_nmi_adjacent=[round(float(NMI[j, j + 1]), 4) for j in range(NM - 1)], route_match_adjacent=[round(float(MATCH[j, j + 1]), 4) for j in range(NM - 1)],
               route_match_ind_adjacent=[round(float(MATCH_IND[j, j + 1]), 4) for j in range(NM - 1)],
               tokens={d: int(R['acc'][d]['n'][-1]) for d in doms})
# local vs global, dense vs moe group means
grp = {}
for nm, sel in (('dense', [l for l in range(L) if l not in moe]), ('moe_local', [l for l in moe if l not in glob_]), ('moe_global', [l for l in moe if l in glob_])):
    grp[nm] = {k: round(float(np.mean(v[sel])), 4) for k, v in (('BI_attn', BI_attn), ('BI_ffn', BI_ffn), ('BI_layer', BI_layer), ('rel_attn', rel['attn']), ('rel_ffn', rel['ffn']))}
summary['group_means'] = grp
# BI_attn by position bucket for local vs global layers (local attention only sees 1024 tokens back)
summary['BI_attn_by_pos'] = {BN[b]: {nm: round(float(np.mean([1 - avg_dom('cos', b)[2 * l, 2 * l + 1] for l in sel])), 4)
                                     for nm, sel in (('local', [l for l in range(L) if l not in glob_]), ('global', sorted(glob_)))} for b in range(4)}
json.dump(summary, open(f'{a.csv}/diag_{TAG}_summary.json', 'w'), indent=1)

# ---------------- figures ----------------
def mark(ax):
    for l in range(L):
        if l in glob_:
            ax.axvspan(l - .5, l + .5, color='#f2e6c9', zorder=0)
        if l not in moe:
            ax.axvspan(l - .5, l + .5, color='#dfe8f5', zorder=0)
    ax.set_xticks(range(L)); ax.set_xlabel('layer (blue = dense FFN, sand = global attention)')

fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
for v, lab in ((BI_layer, 'whole layer'), (BI_attn, 'attention'), (BI_ffn, 'FFN / MoE')):
    ax[0].plot(range(L), v, marker='o', label=lab)
mark(ax[0]); ax[0].set_yscale('log'); ax[0].set_ylabel('BI = 1 - cos(in, out)'); ax[0].legend(); ax[0].set_title('Block influence (all domains)')
for d in doms:
    ax[1].plot(range(L), [1 - mean_over(d, 'cos')[2 * l, 2 * l + 2] for l in range(L)], marker='.', label=d)
mark(ax[1]); ax[1].set_yscale('log'); ax[1].legend(fontsize=7); ax[1].set_title('Whole-layer BI per domain')
plt.tight_layout(); plt.savefig(f'{a.figs}/fig01_block_influence.png', dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
Aall = np.array([angN[n] for n in range(1, 9)]); Alast = np.array([angN_last[n] for n in range(1, 9)])
for k_, (M_, t_) in enumerate(((Aall, 'mean over tokens'), (Alast, 'last token (Gromov et al.)'))):
    im = ax[k_].imshow(M_, aspect='auto', cmap='viridis', origin='lower', extent=(-.5, L - .5, .5, 8.5))
    ax[k_].set_xlabel('first layer l of the block'); ax[k_].set_ylabel('block length n'); ax[k_].set_title('angular distance d(x_l, x_{l+n}) / pi, ' + t_)
    ax[k_].set_xticks(range(L)); plt.colorbar(im, ax=ax[k_])
plt.tight_layout(); plt.savefig(f'{a.figs}/fig02_angular_distance_blocks.png', dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
for k_ in ('attn', 'ffn', 'routed', 'shared'):
    ax[0].plot(range(L), rel[k_], marker='o', label=k_)
mark(ax[0]); ax[0].set_yscale('log'); ax[0].set_ylabel('||delta|| / ||input||'); ax[0].legend(); ax[0].set_title('Relative update size')
ax[1].plot(np.arange(NS) / 2 - .5, norm, marker='.'); ax[1].set_yscale('log'); ax[1].set_xlabel('depth (layer; half steps = after attention)')
ax[1].set_ylabel('mean ||h||'); ax[1].set_title('Residual-stream norm through depth (position 0 excluded)')
plt.tight_layout(); plt.savefig(f'{a.figs}/fig03_update_size_and_norm.png', dpi=130); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(19, 5.8))
bnd = [2 * l for l in range(L + 1)]
im = ax[0].imshow(ckaS[np.ix_(bnd, bnd)], cmap='magma', vmin=0, vmax=1); ax[0].set_title('linear CKA of layer inputs x_0..x_24 (all domains)')
ax[0].set_xticks(range(L + 1)); ax[0].set_yticks(range(L + 1)); plt.colorbar(im, ax=ax[0])
cc = np.mean([R['cka'][d]['centred_cos'].numpy() for d in doms], 0)
im = ax[1].imshow(cc[np.ix_(bnd, bnd)], cmap='magma', vmin=0, vmax=1); ax[1].set_title('cosine of mean-centred states'); plt.colorbar(im, ax=ax[1])
ax[1].set_xticks(range(L + 1)); ax[1].set_yticks(range(L + 1))
im = ax[2].imshow(ckaS, cmap='magma', vmin=0, vmax=1); ax[2].set_title('CKA, all 49 states (even = layer input, odd = after attention)'); plt.colorbar(im, ax=ax[2])
plt.tight_layout(); plt.savefig(f'{a.figs}/fig04_cka_states.png', dpi=130); plt.close()

fig, ax = plt.subplots(2, 4, figsize=(20, 9.5))
for k_, d in enumerate(doms[:8]):
    Mx = R['cka'][d]['states'].numpy()[np.ix_(bnd, bnd)]
    im = ax.flat[k_].imshow(Mx, cmap='magma', vmin=0, vmax=1); ax.flat[k_].set_title(f'CKA layer inputs, {d}')
plt.tight_layout(); plt.savefig(f'{a.figs}/fig05_cka_states_per_domain.png', dpi=110); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(19, 5.8))
for k_, (Mx, t_, lab) in enumerate(((ckaA, 'CKA of attention updates', range(L)), (ckaF, 'CKA of FFN/MoE updates', range(L)), (ckaG, 'CKA of router score vectors (MoE layers)', moe))):
    im = ax[k_].imshow(Mx, cmap='magma', vmin=0, vmax=1); ax[k_].set_title(t_); plt.colorbar(im, ax=ax[k_])
    ax[k_].set_xticks(range(len(lab))); ax[k_].set_xticklabels(lab, fontsize=7); ax[k_].set_yticks(range(len(lab))); ax[k_].set_yticklabels(lab, fontsize=7)
plt.tight_layout(); plt.savefig(f'{a.figs}/fig06_cka_updates_router.png', dpi=130); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(19, 5.8))
for k_, (Mx, t_) in enumerate(((NMI, 'routing NMI (top-1 expert)'), (MATCH, 'best one-to-one expert matching: co-selected share'), (MATCH - MATCH_IND, 'matching share minus independent-routing baseline'))):
    im = ax[k_].imshow(Mx if k_ != 0 else np.where(np.eye(NM) > 0, np.nan, Mx), cmap='viridis'); ax[k_].set_title(t_); plt.colorbar(im, ax=ax[k_])
    ax[k_].set_xticks(range(NM)); ax[k_].set_xticklabels(moe, fontsize=7); ax[k_].set_yticks(range(NM)); ax[k_].set_yticklabels(moe, fontsize=7)
plt.tight_layout(); plt.savefig(f'{a.figs}/fig07_routing_similarity.png', dpi=130); plt.close()

fig, ax = plt.subplots(1, 4, figsize=(22, 5.4))
for k_, kind in enumerate(('attn', 'ffn', 'routed', 'shared')):
    Mx = SUB[kind][0]
    im = ax[k_].imshow(Mx, cmap='viridis', vmin=0, vmax=1); ax[k_].set_title(f'{kind}: energy of layer m (col) in top-64 subspace of l (row)', fontsize=9)
    plt.colorbar(im, ax=ax[k_])
plt.tight_layout(); plt.savefig(f'{a.figs}/fig08_output_subspaces.png', dpi=120); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(19, 4.8))
x_ = np.arange(NS) / 2 - .5
for d in doms:
    ax[0].plot(x_, mean_over(d, 'lens_kl'), label=d); ax[1].plot(x_, mean_over(d, 'tuned_kl'), label=d)
ax[0].set_yscale('log'); ax[1].set_yscale('log'); ax[0].set_title('logit lens: KL(final || lens(s_i))'); ax[1].set_title('linear tuned lens: KL(final || lens)')
ax[0].legend(fontsize=7)
ax[2].plot(x_, lens['lens_top1'], label='logit lens'); ax[2].plot(x_, lens['tuned_top1'], label='tuned lens'); ax[2].set_title('top-1 agreement with the final prediction')
ax[2].legend()
for z in ax:
    z.set_xlabel('depth (layer)'); z.set_xticks(range(-1, L))
plt.tight_layout(); plt.savefig(f'{a.figs}/fig09_logit_lens.png', dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
for b in range(4):
    cb = avg_dom('cos', b)
    ax[0].plot(range(L), [1 - cb[2 * l, 2 * l + 1] for l in range(L)], marker='.', label=BN[b])
    ax[1].plot(range(L), [1 - cb[2 * l + 1, 2 * l + 2] for l in range(L)], marker='.', label=BN[b])
for z, t_ in zip(ax, ('attention BI by token position', 'FFN/MoE BI by token position')):
    mark(z); z.set_yscale('log'); z.legend(fontsize=8); z.set_title(t_)
plt.tight_layout(); plt.savefig(f'{a.figs}/fig10_bi_by_position.png', dpi=130); plt.close()
print(json.dumps({k: summary[k] for k in ('redundant_by_criterion', 'best_block_by_angular', 'group_means', 'BI_attn_by_pos')}, indent=0))
