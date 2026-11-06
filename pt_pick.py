#!/usr/bin/env python3
"""Post-training selection, final stage: pick by evidence, difficulty and diversity, then pack masked-SFT rows.

Drops: IFD >= 1 (prompt does not explain the response), hardest 3% by NLL (mostly noise), easiest 15% (nothing to learn).
Picks: k-means on prompt embeddings; each cluster's quota grows with sqrt(size), so no template dominates.
Within a cluster: higher evidence tier first, then closest to the task's median difficulty.
Each pack also carries a replay share from the other tasks to protect general ability.
"""
import argparse, hashlib, json, os, random
import numpy as np, tiktoken, torch

SEQ, EOT = 8192, 100257
PAD = 198   # plain newline token, mask 0: padding must not be EOT, or every pad token becomes its own attention segment


def kmeans(x, k, iters=12):
    x = torch.from_numpy(x).float().cuda() if torch.cuda.is_available() else torch.from_numpy(x).float()
    x = torch.nn.functional.normalize(x, dim=1)
    c = x[torch.randperm(len(x), device=x.device)[:k]].clone()
    for _ in range(iters):
        a = torch.cat([(x[i:i + 65536] @ c.T).argmax(1) for i in range(0, len(x), 65536)])
        c.zero_().index_add_(0, a, x)
        c = torch.nn.functional.normalize(c, dim=1)
    return a.cpu().numpy()


def select(prefix, budget):
    z = np.load(prefix + '.npz')
    rows = [json.loads(l) for l in open(prefix + '.uids.jsonl')]
    ctx, alone = z['nll_ctx'].astype(float), z['nll_alone'].astype(float)
    ok = (ctx > 0) & (alone > 0) & np.isfinite(ctx) & np.isfinite(alone)
    ifd = np.where(ok, ctx / np.maximum(alone, 1e-6), 9)
    if 'coder' in prefix:      # execution verdicts, when present, overrule everything else
        verdict = {}
        path = os.path.dirname(prefix) + '/coder.exec.jsonl'
        for l in open(path):
            u, s = json.loads(l); verdict[u] = s
        ok &= np.array([verdict.get(r['uid'], 'no_tests') == 'pass' for r in rows])
    lo, hi = np.quantile(ctx[ok], [.15, .97])
    keep = ok & (ifd < 1) & (ctx >= lo) & (ctx <= hi)
    idx = np.flatnonzero(keep)
    print(os.path.basename(prefix), 'rows', len(rows), 'ok', int(ok.sum()), 'kept', len(idx), 'median_nll', round(float(np.median(ctx[idx])), 3), flush=True)
    k = max(16, min(2048, len(idx) // 200))
    cluster = kmeans(z['emb'][idx].astype(np.float32), k)
    median = np.median(ctx[idx])
    groups = {}
    for pos, g in zip(idx, cluster):
        groups.setdefault(int(g), []).append(int(pos))
    for g in groups.values():
        g.sort(key=lambda i: (-rows[i]['tier'], abs(ctx[i] - median)))
    weight = {g: len(v) ** .5 for g, v in groups.items()}
    total_w = sum(weight.values())
    size = lambda i: rows[i].get('ntok') or (len(rows[i]['response']) + len(rows[i]['prompt'])) // 3
    mean = np.mean([size(i) for i in idx[:5000]])
    want = budget / mean
    picked, spent = [], 0
    for g, v in groups.items():
        for i in v[:max(1, round(want * weight[g] / total_w))]:
            picked.append(rows[i]); spent += size(i)
    print(' picked', len(picked), 'tokens', spent, 'clusters', len(groups), flush=True)
    return picked


def encode(enc, r):
    p = [EOT] + enc('Question: ' + r['prompt'].strip() + '\nAnswer:')
    t = enc(' ' + r['response'].strip() + '\n\n') + [EOT]
    return (p + t, [0] * len(p) + [1] * len(t)) if len(p) + len(t) <= SEQ + 1 else None


def write(out, task, own, replay, seed):
    os.makedirs(out)
    enc = tiktoken.get_encoding('cl100k_base').encode_ordinary
    rng = random.Random(seed)
    train, val = [], []
    mine = {r['uid'] for r in own}
    for r in own + replay:
        e = encode(enc, r)
        if e is None:
            continue
        (val if r['uid'] in mine and int(hashlib.sha1(r['uid'].encode()).hexdigest()[:6], 16) % 100 == 0 else train).append(e)
    rng.shuffle(train)
    train.sort(key=lambda e: -len(e[0]))     # first-fit decreasing: nothing is truncated
    bins = []
    free = []
    for ids, mask in train:
        for b in range(max(0, len(bins) - 64), len(bins)):
            if free[b] >= len(ids):
                bins[b][0].extend(ids); bins[b][1].extend(mask); free[b] -= len(ids)
                break
        else:
            bins.append((list(ids), list(mask))); free.append(SEQ + 1 - len(ids))
    rng.shuffle(bins)
    with open(f'{out}/rows.bin', 'wb') as fr, open(f'{out}/mask.bin', 'wb') as fm:
        for ids, mask in bins:
            a = np.full(SEQ + 1, PAD, dtype=np.uint32); m = np.zeros(SEQ + 1, dtype=np.uint8)
            a[:len(ids)] = ids; m[:len(mask)] = mask
            a.tofile(fr); m.tofile(fm)
    meta = dict(kind='sft', seq=SEQ, rows=len(bins), specialist=task, tokens=sum(len(e[0]) for e in train),
                target_tokens=sum(sum(e[1]) for e in train), own=len(own), replay=len(replay), val=len(val),
                fill=round(sum(len(b[0]) for b in bins) / (len(bins) * (SEQ + 1)), 4))
    json.dump(meta, open(f'{out}/meta.json', 'w'), indent=1)
    with open(f'{out}/val.jsonl', 'w') as s:
        for ids, mask in val:
            s.write(json.dumps([ids, mask]) + '\n')
    print('PACK', json.dumps(meta), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--budget', default='chat=300e6,coder=300e6,math=400e6')
    ap.add_argument('--replay', type=float, default=.2); ap.add_argument('--seed', type=int, default=20261106); ap.add_argument('--tag', default='v1')
    a = ap.parse_args()
    budget = {k: float(v) for k, v in (x.split('=') for x in a.budget.split(','))}
    picks = {t: select(f'{a.root}/{t}.score', b) for t, b in budget.items()}
    rng = random.Random(a.seed)
    for task, own in picks.items():
        others = [r for t, v in picks.items() if t != task for r in v]
        rng.shuffle(others)
        write(f'{a.root}/pack_{task}_{a.tag}', task, own, others[:round(len(own) * a.replay / (1 - a.replay))], a.seed)


if __name__ == '__main__':
    main()
