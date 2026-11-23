"""Direct preference optimisation of an SFT checkpoint (Verse 1B / Canto 3.3B) on the native stack of train_chat.py.
pairs jsonl: {"messages": prompt turns (ending with a user turn), "chosen": str, "rejected": str, ...}. Each pair is
rendered twice (prompt + chosen, prompt + rejected, chat_format), both sides packed in the same row as separate
documents; loss positions = the final assistant reply + its end-of-turn token.
Per side: sequence log-prob sum over those positions (head + softcap + log-softmax in chunks, recomputed in backward).
Reference log-probs: one no-grad pass of the frozen start checkpoint over all pairs before training (cached in OUT).
Loss per pair: -log sigmoid(beta * ((pc - rc) - (pr - rr)))  +  sft_w * NLL(chosen) / |chosen|     (DPO + chosen NLL, "RPO");
--loss apo_zero: (1 - sigmoid(beta (pc - rc))) + sigmoid(beta (pr - rr)) + the same chosen NLL term
--ul-w W (2026-11-22, Saga): token-level unlikelihood (Welleck et al. 2019) on the REPEATED part of looping rejected
replies: from the first token whose 8-token window already occurred earlier in the reply, add W * mean(-log(1 - p(token)))
over those positions (pairs whose "kind" contains "loop"). Pushes down "copy the previous span" directly, not only the sequence.
Logs reward accuracy and margins. Checkpoints as train_chat.py.
usage: train_dpo.py --kind K --init SFT.pt --pairs P.jsonl --out OUT [--beta 0.1 --sft-w 0.2 --lr 2e-5 --epochs 1]"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import train_chat as TC                              # loader, masked fused CE patch, doc_starts
import chat_format as CF
K, backend = TC.K, TC.backend
from kf13_opt import NorMuon
from omni_lr_schedule import lr_factor


def loop_onset(toks, n=8):
    seen = set()
    for i in range(len(toks) - n + 1):
        w = tuple(toks[i:i + n])
        if w in seen: return i
        seen.add(w)
    return None


def build_rows(kind, pairs, seq):
    """Rows of packed pairs: ids, loss mask, side id per position (-1 none; 2*j chosen, 2*j+1 rejected of pair j)."""
    enc = CF.encoder(kind); L = seq + 1; eot = CF.EOT_ID[kind]
    rows, cur, curside, curul, fill = [], [], [], [], 0
    kept = []
    for j, p in enumerate(pairs):
        sides = []
        for s, txt in ((0, p['chosen']), (1, p['rejected'])):
            ids_p, _ = CF.render(kind, p['messages'], enc)
            full, mask = CF.render(kind, p['messages'] + [{'role': 'assistant', 'content': txt}], enc)
            mask = [0] * len(ids_p) + mask[len(ids_p):]          # only the final reply carries loss
            ul = [0] * len(full)
            if s == 1 and 'loop' in str(p.get('kind', '')):
                # a looping rejected reply was cut at the length cap: the end-of-turn token render() appends is not part of
                # what the model did, and pushing it down would teach "never stop" -> no loss on it (DPO or unlikelihood)
                mask = [0 if (m and t == CF.END_ID[kind]) else m for m, t in zip(mask, full)]
                on = loop_onset(full[len(ids_p):])
                if on is not None:
                    for t in range(len(ids_p) + on, len(full)):
                        ul[t] = mask[t]
            sides.append((full, mask, 2 * len(kept) + s, ul))
        n = len(sides[0][0]) + len(sides[1][0])
        if n > L: continue
        kept.append(j)
        if fill + n > L:
            rows.append((cur, curside, curul)); cur, curside, curul, fill = [], [], [], 0
        for full, mask, sid, ul in sides:
            cur.extend(full); curside.extend([sid if m else -1 for m in mask]); curul.extend(ul); fill += len(full)
    if cur: rows.append((cur, curside, curul))
    R = np.full((len(rows), L), eot, dtype=np.int64); S = np.full((len(rows), L), -1, dtype=np.int64); U = np.zeros((len(rows), L), dtype=np.int8)
    for i, (ids, sd, ul) in enumerate(rows):
        R[i, :len(ids)] = ids; S[i, :len(sd)] = sd; U[i, :len(ul)] = ul
    return R, S, U, kept


def seq_logps(model, c, kind, x, y_side, mk, n_sides, want_tok=False):
    """Sum of log p(target) per side id over the positions with a side id (targets = next token)."""
    h = model.hidden(x, mk).reshape(-1, c.d)
    tgt = x.new_zeros(x.shape); tgt[:, :-1] = x[:, 1:]
    side = y_side.reshape(-1); keep = side >= 0
    hk, tk, sk = h[keep], tgt.reshape(-1)[keep], side[keep]
    W = model.head.weight
    def chunk(hh, tt):
        z = F.linear(hh.to(torch.bfloat16), W.to(torch.bfloat16)).float(); z = c.softcap * torch.tanh(z / c.softcap)
        return torch.log_softmax(z, -1).gather(-1, tt[:, None])[:, 0]
    lp = torch.cat([checkpoint(chunk, hk[i:i + 4096], tk[i:i + 4096], use_reentrant=False) for i in range(0, hk.size(0), 4096)])
    out = torch.zeros(n_sides, device=x.device, dtype=torch.float32).index_add_(0, sk, lp)
    cnt = torch.zeros(n_sides, device=x.device, dtype=torch.float32).index_add_(0, sk, torch.ones_like(lp))
    return (out, cnt, lp, keep) if want_tok else (out, cnt)


def masks_for(x, eot, c):
    b, t = x.shape; bounds = []
    xn = x.cpu().numpy()
    for r in range(b):
        st = np.unique(np.concatenate(([0], TC.doc_starts(xn[r], eot), [t]))); bounds.extend((r * t + st[:-1]).tolist())
    bounds.append(b * t); off = np.asarray(bounds, dtype=np.int32)
    cu = torch.from_numpy(off).cuda(); mx = int(np.diff(off).max())
    return backend.VarlenMask(cu, mx, c.window), backend.VarlenMask(cu, mx, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True); ap.add_argument('--init', required=True); ap.add_argument('--pairs', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--beta', type=float, default=0.1); ap.add_argument('--sft-w', type=float, default=0.2)
    ap.add_argument('--loss', default='dpo', choices=['dpo', 'apo_zero'], help='apo_zero: anchored, stable for small models (2026-11-22)')
    ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--emb-lr', type=float, default=2e-6); ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--rows-per-step', type=int, default=64); ap.add_argument('--micro', type=int, default=8); ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--ul-w', type=float, default=0.0); ap.add_argument('--save-every', type=int, default=100); ap.add_argument('--seed', type=int, default=20261119)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); torch.backends.cuda.matmul.allow_tf32 = True; torch._dynamo.config.recompile_limit = 64
    backend.configure_performance(True); backend.enable_fa4()
    K.newton_schulz = torch.compile(K.newton_schulz, dynamic=True)
    model, c, meta = TC.load(a.kind, a.init); eot = TC.EOT[a.kind]
    for b in model.blocks: b.compile(dynamic=False)
    pairs = [json.loads(l) for l in open(a.pairs)]
    random.Random(a.seed).shuffle(pairs)
    R, S, U, kept = build_rows(a.kind, pairs, c.seq); n_sides = 2 * len(kept)
    log = open(f'{a.out}/log.jsonl', 'a')
    def emit(d):
        d = dict(time=round(time.time(), 1), **d); log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)
    emit(dict(event='start', args=vars(a), pairs=len(pairs), kept=len(kept), rows=len(R), ul_tokens=int(U.sum())))
    shadow = K.Shadow(model)
    # reference log-probs (frozen start model)
    ref = torch.zeros(n_sides, device='cuda'); refc = torch.zeros(n_sides, device='cuda')
    model.eval()
    with torch.no_grad(), shadow.on(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(R), a.micro):
            x = torch.from_numpy(R[i:i + a.micro, :-1]).cuda(); sd = torch.from_numpy(S[i:i + a.micro, :-1]).cuda()
            # side ids are attached to the predicted token's position: shift so position t predicts token t+1
            ys = torch.full_like(sd, -1); ys[:, :-1] = torch.from_numpy(S[i:i + a.micro, 1:-1]).cuda()
            lp, cnt = seq_logps(model, c, a.kind, x, ys, masks_for(x, eot, c), n_sides); ref += lp; refc += cnt
    model.train(); torch.save(dict(ref=ref.cpu(), cnt=refc.cpu()), f'{a.out}/ref_logps.pt'); emit(dict(event='ref_done', mean_ref=round(float((ref / refc.clamp(min=1)).mean()), 4)))
    muon, router, flat = [], [], []
    for n, p in model.named_parameters():
        if n.startswith(('emb', 'head')): continue
        (router if n.endswith('router') else muon if p.dim() >= 2 else flat).append(p)
    om = NorMuon(muon, lr=a.lr, orthogonalize=K.newton_schulz)
    emb_w = model.emb.base.weight if a.kind in ('verse1b', 'saga7b') else model.emb.weight
    ag = [dict(params=[emb_w], lr=a.emb_lr, weight_decay=0.), dict(params=router, lr=0., weight_decay=0.), dict(params=flat, lr=a.lr, weight_decay=0.)]
    if a.kind == 'canto3b': ag.append(dict(params=[model.head.weight], lr=a.emb_lr, weight_decay=0.))
    oa = torch.optim.AdamW(ag, betas=(.9, .95), eps=1e-10, fused=True)
    groups = om.param_groups + oa.param_groups; base = [g['lr'] for g in groups]
    steps = max(1, int(len(R) * a.epochs / a.rows_per_step)); order = np.random.default_rng(a.seed).permutation(len(R))
    order = np.concatenate([order] * (int(np.ceil(a.epochs)) + 1))
    t0 = time.time()
    for step in range(steps):
        f = lr_factor(step, steps, a.warmup, 'wsd', 0, steps - a.warmup)
        for g, b in zip(groups, base): g['lr'] = b * f
        idx = order[step * a.rows_per_step:(step + 1) * a.rows_per_step]
        stats = torch.zeros(4, device='cuda'); npairs = 0; ul_sum = 0.0
        with shadow.on(train=True):
            for i in range(0, len(idx), a.micro):
                ii = np.sort(idx[i:i + a.micro])
                x = torch.from_numpy(R[ii, :-1]).cuda(); ys = torch.full(x.shape, -1, dtype=torch.long, device='cuda')
                ys[:, :-1] = torch.from_numpy(S[ii, 1:-1]).cuda()
                sides = torch.unique(ys[ys >= 0]); pj = torch.unique(sides // 2)
                uy = torch.zeros_like(ys); uy[:, :-1] = torch.from_numpy(U[ii, 1:-1].astype(np.int64)).cuda()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lp, cnt, tok_lp, keep = seq_logps(model, c, a.kind, x, ys, masks_for(x, eot, c), n_sides, want_tok=True)
                uk = uy.reshape(-1)[keep].float(); ul = torch.zeros((), device='cuda')
                if a.ul_w > 0 and uk.sum() > 0:
                    ul = -(torch.log1p(-tok_lp.exp().clamp(max=1 - 1e-5)) * uk).sum() / uk.sum()
                pc, pr = lp[2 * pj], lp[2 * pj + 1]; rc, rr = ref[2 * pj], ref[2 * pj + 1]
                margin = a.beta * ((pc - rc) - (pr - rr))
                if a.loss == 'apo_zero':     # APO-zero (D'Oosterlinck et al. 2024): raise chosen above its reference, lower rejected
                    core = (1 - torch.sigmoid(a.beta * (pc - rc))) + torch.sigmoid(a.beta * (pr - rr))
                else:                         # DPO (sigmoid)
                    core = -F.logsigmoid(margin)
                loss = (core + a.sft_w * (-pc / cnt[2 * pj].clamp(min=1))).sum()
                (loss / max(1, len(kept) * a.rows_per_step / len(R)) + a.ul_w * ul * len(ii) / len(idx)).backward()
                ul_sum += float(ul.detach()) * len(ii) / len(idx)
                stats += torch.stack([loss.detach(), (margin > 0).float().sum(), margin.detach().sum(), torch.tensor(float(len(pj)), device='cuda')])
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        om.step(); oa.step(); backend.clear_head_cache(); om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
        for b in model.blocks:
            if b.is_moe: b.ffn.load.zero_()
        if step % 5 == 0 or step == steps - 1:
            s = stats.tolist(); n = max(1, s[3])
            emit(dict(step=step + 1, steps=steps, loss=round(s[0] / n, 4), reward_acc=round(s[1] / n, 4), margin=round(s[2] / n, 4), gnorm=round(float(gn), 3), ul=round(ul_sum, 4),
                      lr=round(groups[0]['lr'], 9), sec=round(time.time() - t0, 1)))
        if (step + 1) % a.save_every == 0 or step == steps - 1:
            sd = {k: (v.detach().to('cpu', torch.bfloat16) if v.is_floating_point() and v.dim() >= 2 and not k.endswith('router') else v.detach().cpu())
                  for k, v in model.state_dict().items()}
            p = f'{a.out}/step_{step + 1:06d}.pt'; torch.save(dict(model=sd, cfg=meta['cfg'], rope=meta['rope'], step=step + 1, kind=a.kind, mode='chat_dpo', args=vars(a)), p + '.tmp')
            os.replace(p + '.tmp', p); emit(dict(event='saved', path=p))
    emit(dict(event='done'))


if __name__ == '__main__':
    main()
