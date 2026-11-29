#!/usr/bin/env python3
"""Phase 1: how similar are x24q's layers? Forward passes only.

Data: per domain (tok/heldout 7 domains + plain-text chat), --docs documents, each [EOT] + first --seq-1 tokens. Even-numbered
documents ("fit") only train the linear tuned lens; odd-numbered ("eval") documents feed every metric. Position 0 (the EOT
attention sink, huge norm) is excluded from all statistics. Position buckets: [1,64) [64,512) [512,1024) [1024,seq) + all.

Residual states s0..s48: s0 = embedding, s(2l+1) = after attention of layer l, s(2l+2) = after FFN/MoE of layer l.
Accumulated per domain and position bucket:
  cos[i,j]    mean over tokens of cos(s_i, s_j)            -> ShortGPT BI = 1 - cos(in, out) per sub-block / layer,
  ang[i,j]    mean of arccos(cos)/pi                       -> Gromov angular distance of n-layer blocks (s_2l vs s_2(l+n))
  last_cos    the same at each document's last token (Gromov's protocol)
  norm[i]     mean ||s_i||; rel[part][l] mean ||delta|| / ||input|| for attention, FFN, routed experts, shared expert
  lens_kl/top1/nll[i]  logit lens (final norm + head on s_i): KL(final || lens), top-1 agreement with final, NLL of the text
  tuned_*[i]  same with a linear "tuned lens" s_i -> s_48 (ridge, fit on the fit documents of all domains)
Per domain on a token subsample (--sub per document): linear CKA between all residual states, attention updates, FFN updates
and MoE router score vectors; cosine of mean-centred states.
Pooled over domains: routing co-selection counts between MoE layers (top-k and top-1), expert loads per domain, and the
covariance of every sub-block's output (principal output subspaces).
usage: diag_layers.py --out ../results/diag_x24q.pt [--docs 64] [--seq 2048] [--sub 160]"""
import argparse, json, math, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as C

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--docs', type=int, default=64)
ap.add_argument('--seq', type=int, default=2048); ap.add_argument('--sub', type=int, default=160); ap.add_argument('--domains', default=','.join(C.DOMAINS))
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
t0 = time.time()
model = C.build_x24q()
cfg = model.config; L = cfg.n_layer; NS = 2 * L + 1; D = cfg.d; E = cfg.n_exp; K = cfg.moe_top_k
moe_l = [i for i, b in enumerate(model.blocks) if b.is_moe]; NM = len(moe_l)
glob_l = [i for i, b in enumerate(model.blocks) if b.is_global]
print('DIAG layers', L, 'moe', moe_l, 'global', glob_l, flush=True)
doms = a.domains.split(',')
data = C.docs(a.docs, a.seq, domains=doms)
print('DIAG docs', {d: (len(r), int(np.mean([len(x) for x in r]))) for d, r in data.items()}, f'{time.time() - t0:.0f} s', flush=True)
EDGES = [1, 64, 512, 1024, 10 ** 9]; NB = len(EDGES)        # buckets 0..3 + 4 = all
g = torch.Generator(device='cpu').manual_seed(1234)


def bucket_onehot(T):
    p = torch.arange(T, device='cuda')
    oh = torch.zeros(T, NB, device='cuda', dtype=torch.float64)
    for b in range(NB - 1):
        oh[(p >= EDGES[b]) & (p < EDGES[b + 1]), b] = 1
    oh[1:, NB - 1] = 1
    return oh


# ---------------- sanity: block-by-block forward == model.forward ----------------
ids = data[doms[0]][1]
with torch.no_grad():
    ref = model(input_ids=torch.tensor([ids], device='cuda')).logits[0].float()
    o = C.forward_states(model, ids)
    t = torch.tensor(ids[1:], device='cuda')
    nll_ref = float(F.cross_entropy(ref[:-1], t)); nll_me = float(F.cross_entropy(o['logits'][:-1], t))
    sanity = dict(nll_model_forward=nll_ref, nll_block_loop=nll_me, max_abs_logit_diff=float((ref - o['logits']).abs().max()),
                  top1_agree=float((ref.argmax(-1) == o['logits'].argmax(-1)).float().mean()))
print('DIAG sanity', json.dumps(sanity), flush=True)
del o, ref

# ---------------- pass 1: tuned-lens fit (even docs, all domains) ----------------
XtX = torch.zeros(NS, D + 1, D + 1, device='cuda', dtype=torch.float64)
XtY = torch.zeros(NS, D + 1, D, device='cuda', dtype=torch.float64)
nfit = 0
with torch.no_grad():
    for d in doms:
        for ids in data[d][0::2]:
            o = C.forward_states(model, ids); S = o['S'][:, 1:]                       # drop position 0
            Xb = torch.cat([S, torch.ones(NS, S.size(1), 1, device='cuda')], -1).double()
            XtX += Xb.transpose(1, 2) @ Xb; XtY += Xb.transpose(1, 2) @ S[-1].double()[None]
            nfit += S.size(1)
lens_W = []
for i in range(NS):
    A = XtX[i]; lam = 1e-4 * A.diagonal()[:D].mean()
    lens_W.append(torch.linalg.solve(A + lam * torch.eye(D + 1, device='cuda', dtype=torch.float64), XtY[i]).float())
lens_W = torch.stack(lens_W)                                                          # (NS, D+1, D)
del XtX, XtY
print('DIAG tuned lens fit on', nfit, 'tokens', f'{time.time() - t0:.0f} s', flush=True)

# ---------------- pass 2: metrics on eval docs ----------------
Z = lambda *s: torch.zeros(*s, device='cuda', dtype=torch.float64)
acc = {}
for d in doms:
    acc[d] = dict(cos=Z(NB, NS, NS), ang=Z(NB, NS, NS), n=Z(NB), norm=Z(NB, NS), rel_attn=Z(NB, L), rel_ffn=Z(NB, L), rel_routed=Z(NB, L),
                  rel_shared=Z(NB, L), cos_routed_shared=Z(NB, L), lens_kl=Z(NB, NS), lens_top1=Z(NB, NS), lens_nll=Z(NB, NS),
                  tuned_kl=Z(NB, NS), tuned_top1=Z(NB, NS), tuned_nll=Z(NB, NS), last_cos=Z(NS, NS), n_last=Z(1),
                  load=Z(NM, E), ent=Z(NM))
co_k = Z(NM, NM, E, E); co_1 = Z(NM, NM, E, E)
cov = {k: Z(L, D, D) for k in ('attn', 'ffn', 'routed', 'shared')}
sub = {d: [] for d in doms}                     # per doc: dict of subsampled features
with torch.no_grad():
    for d in doms:
        A_ = acc[d]
        for ids in data[d][1::2]:
            o = C.forward_states(model, ids); T = len(ids)
            S = o['S']; oh = bucket_onehot(T)                                          # (T, NB)
            Sn = F.normalize(S, dim=-1)
            cs = torch.einsum('itd,jtd->ijt', Sn, Sn).clamp(-1, 1)                    # (NS, NS, T)
            A_['cos'] += torch.einsum('ijt,tb->bij', cs.double(), oh)
            A_['ang'] += torch.einsum('ijt,tb->bij', (torch.arccos(cs) / math.pi).double(), oh)
            A_['n'] += oh.sum(0)
            A_['last_cos'] += cs[:, :, -1].double(); A_['n_last'] += 1
            nr = S.norm(dim=-1)                                                        # (NS, T)
            A_['norm'] += (nr.double() @ oh).T
            att = S[1::2] - S[0:-1:2]; ffn = S[2::2] - S[1::2]                         # (L, T, d)
            rt = torch.stack(o['routed']); sh = torch.stack(o['shared'])
            A_['rel_attn'] += ((att.norm(dim=-1) / nr[0:-1:2]).double() @ oh).T
            A_['rel_ffn'] += ((ffn.norm(dim=-1) / nr[1::2]).double() @ oh).T
            A_['rel_routed'] += ((rt.norm(dim=-1) / nr[1::2]).double() @ oh).T
            A_['rel_shared'] += ((sh.norm(dim=-1) / nr[1::2]).double() @ oh).T
            A_['cos_routed_shared'] += (F.cosine_similarity(rt, sh, dim=-1).nan_to_num(0).double() @ oh).T
            # logit lens and tuned lens
            lf = F.log_softmax(o['logits'], -1); pf = lf.exp(); tgt = torch.tensor(ids[1:] + [0], device='cuda')
            top_f = o['logits'].argmax(-1)
            for i in range(NS):
                for kind, s_ in (('lens', S[i]), ('tuned', torch.cat([S[i], torch.ones(T, 1, device='cuda')], -1) @ lens_W[i])):
                    li = F.log_softmax(C.lens_logits(model, s_), -1)
                    kl = (pf * (lf - li)).sum(-1)
                    nll = -li.gather(1, tgt[:, None])[:, 0]; nll[-1] = 0
                    A_[kind + '_kl'][:, i] += kl.double() @ oh
                    A_[kind + '_top1'][:, i] += (li.argmax(-1) == top_f).double() @ oh
                    ohn = oh.clone(); ohn[-1] = 0                                     # last position has no next token
                    A_[kind + '_nll'][:, i] += nll.double() @ ohn
                    del li
            # routing
            for j, l in enumerate(moe_l):
                tp = o['top'][l][1:]
                A_['load'][j] += torch.bincount(tp.reshape(-1), minlength=E).double()
                gs = o['gate'][l][1:]; pr = gs / gs.sum(-1, keepdim=True)
                A_['ent'][j] += float(-(pr * pr.clamp_min(1e-12).log()).sum(-1).sum())
            Rk = torch.zeros(NM, T - 1, E, device='cuda'); R1 = torch.zeros(NM, T - 1, E, device='cuda')
            for j, l in enumerate(moe_l):
                tp = o['top'][l][1:]
                Rk[j].scatter_(1, tp, 1.)
                gsel = o['gate'][l][1:].gather(1, tp)                                   # top-1 = highest gate weight among chosen
                R1[j].scatter_(1, tp.gather(1, gsel.argmax(1, keepdim=True)), 1.)
            co_k += torch.einsum('ate,btf->abef', Rk, Rk).double(); co_1 += torch.einsum('ate,btf->abef', R1, R1).double()
            for k_, X_ in (('attn', att), ('ffn', ffn), ('routed', rt), ('shared', sh)):
                Xc = X_[:, 1:]
                cov[k_] += torch.einsum('ltd,lte->lde', Xc, Xc).double()
            # token subsample for CKA
            p = torch.randperm(T - 1, generator=g)[:a.sub] + 1
            p = p.cuda()
            sub[d].append(dict(S=S[:, p].cpu(), att=att[:, p].cpu(), ffn=ffn[:, p].cpu(),
                               gate=torch.stack([o['gate'][l][p] for l in moe_l]).cpu(), pos=p.cpu()))
            del o, S, Sn, cs, att, ffn, rt, sh
        print('DIAG', d, 'eval tokens', int(A_['n'][-1]), f'{time.time() - t0:.0f} s', flush=True)


def cka_matrix(feats):
    """linear CKA between all pairs of feature sets feats (P, n, f) (rows = the same tokens), via centred Gram matrices."""
    G = []
    for X in feats:
        X = X.cuda().double(); X = X - X.mean(0)                                       # centred features = centred Gram
        G.append((X @ X.T).float().reshape(-1))
    G = torch.stack(G)
    hs = (G @ G.T).double()                                                            # fp32 GEMM (TF32 off)
    del G
    dg = hs.diagonal().clamp_min(1e-30).sqrt()
    return (hs / dg[:, None] / dg[None, :]).cpu()


res = dict(cfg=dict(L=L, moe_layers=moe_l, global_layers=glob_l, edges=EDGES, docs=a.docs, seq=a.seq), sanity=sanity,
           acc={d: {k: v.cpu() for k, v in A_.items()} for d, A_ in acc.items()}, co_k=co_k.cpu(), co_1=co_1.cpu())
# principal output subspaces: eigenvectors of the covariance of each sub-block's output (pooled domains)
eig = {}
for k_, Cm in cov.items():
    ev, U = torch.linalg.eigh(Cm)                                                       # ascending
    eig[k_] = dict(val=ev.flip(-1).float().cpu(), vec=U.flip(-1)[:, :, :256].float().cpu())
res['eig'] = eig
del cov
# CKA per domain and pooled
cka = {}
with torch.no_grad():
    pooled = []
    for d in doms:
        Sx = torch.cat([s['S'] for s in sub[d]], 1); At = torch.cat([s['att'] for s in sub[d]], 1); Ff = torch.cat([s['ffn'] for s in sub[d]], 1)
        Gt = torch.cat([s['gate'] for s in sub[d]], 1)
        n = Sx.size(1)
        cka[d] = dict(n=n, states=cka_matrix(Sx), attn=cka_matrix(At), ffn=cka_matrix(Ff), gate=cka_matrix(Gt))
        Xc = (Sx - Sx.mean(1, keepdim=True)).cuda(); Xn = F.normalize(Xc, dim=-1)
        cka[d]['centred_cos'] = torch.einsum('itd,jtd->ij', Xn, Xn).cpu() / n
        sel = torch.randperm(n, generator=g)[:1000]
        pooled.append((Sx[:, sel], At[:, sel], Ff[:, sel], Gt[:, sel]))
        print('DIAG cka', d, n, f'{time.time() - t0:.0f} s', flush=True)
        del Xc, Xn
    Sx, At, Ff, Gt = (torch.cat([p[i] for p in pooled], 1) for i in range(4))
    cka['ALL'] = dict(n=Sx.size(1), states=cka_matrix(Sx), attn=cka_matrix(At), ffn=cka_matrix(Ff), gate=cka_matrix(Gt))
res['cka'] = cka
res['seconds'] = round(time.time() - t0)
torch.save(res, a.out)
print('DIAG_DONE', a.out, res['seconds'], 's', flush=True)
