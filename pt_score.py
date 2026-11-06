#!/usr/bin/env python3
"""Post-training selection, model stage: the base model scores every surviving sample.

nll_ctx   mean NLL of the response given the prompt
nll_alone mean NLL of the response without the prompt
IFD = nll_ctx / nll_alone: near or above 1 means the prompt does not help predict the response, i.e. a poor pairing.
emb: mean final hidden state over prompt tokens, randomly projected to 128 dims, for diversity clustering.
Responses are scored on their first 1024 tokens to bound cost.
"""
import argparse, faulthandler, json, os, random, time
import numpy as np, tiktoken, torch
import torch.nn.functional as F
import keyframe_train_take5_v4 as K
import keyframe_extreme_backend as Backend
from keyframe_extreme_bench import load_model

SEQ, MICRO, MAX_T, MAX_P = 8192, 8, 1024, 2048


def packed(items):
    """items: (index, prefix_ids, target_ids). Yields (rows [MICRO,SEQ+?], spans)."""
    rows, spans, cur, cur_spans = [], [], [], []
    for index, p, t in items:
        n = len(p) + len(t)
        if len(cur) + n > SEQ:
            rows.append(cur); spans.append(cur_spans); cur, cur_spans = [], []
        start = len(cur)
        cur_spans.append((index, start, start + len(p), start + n))
        cur += p + t
        if len(rows) == MICRO:
            yield rows, spans
            rows, spans = [], []
    if cur:
        rows.append(cur); spans.append(cur_spans)
    if rows:
        yield rows, spans


@torch.inference_mode()
def run(model, c, shadow, items, n, proj=None):
    total, count = torch.zeros(n, device='cuda'), torch.zeros(n, device='cuda')
    emb = torch.zeros(n, proj.shape[1], device='cuda') if proj is not None else None
    w = model.head.weight.bfloat16()
    done, start = 0, time.time()
    for rows, spans in packed(items):
        arr = np.full((MICRO, SEQ), K.EOT, dtype=np.int64)
        for i, r in enumerate(rows):
            arr[i, :len(r)] = r
        x = torch.from_numpy(arr).cuda()
        with shadow.on(), torch.autocast('cuda', dtype=torch.bfloat16):
            h = model.hidden(x, Backend.masks_from_cpu(arr, c))
        pos, tgt, owner = [], [], []
        for i, sp in enumerate(spans):
            for index, a, b, e in sp:
                p = np.arange(b - 1, e - 1) + i * SEQ
                pos.append(p); tgt.append(arr[i, b:e]); owner.append(np.full(len(p), index))
                if proj is not None:
                    emb[index] = (h[i, a:b].float().mean(0) @ proj)
        pos, tgt, owner = (torch.from_numpy(np.concatenate(v)).cuda() for v in (pos, tgt, owner))
        flat = h.reshape(-1, h.shape[-1])
        for s in range(0, len(pos), 8192):
            logits = F.linear(flat[pos[s:s + 8192]].bfloat16(), w).float()
            logits = c.softcap * torch.tanh(logits / c.softcap)
            nll = F.cross_entropy(logits, tgt[s:s + 8192], reduction='none')
            total.index_add_(0, owner[s:s + 8192], nll)
            count.index_add_(0, owner[s:s + 8192], torch.ones_like(nll))
        done += 1
        if done % 200 == 0:
            print('SCORE', done, round(done * MICRO * SEQ / (time.time() - start)), 'tok/s', flush=True)
    return (total / count.clamp_min(1)).cpu().numpy(), (emb.half().cpu().numpy() if emb is not None else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--input', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--cap', type=int, default=0, help='random row cap before scoring'); ap.add_argument('--exec-verdicts', default='')
    a = ap.parse_args()
    t0 = time.time()
    faulthandler.dump_traceback_later(180, repeat=True)
    enc = tiktoken.get_encoding('cl100k_base')
    rows = [json.loads(l) for l in open(a.input)]
    if a.exec_verdicts:      # GPU time only for code that really passed its tests
        passed = {u for u, s in map(json.loads, open(a.exec_verdicts)) if s == 'pass'}
        rows = [r for r in rows if r['uid'] in passed]
    random.Random(1).shuffle(rows)
    if a.cap:
        rows = rows[:a.cap]
    ctx, alone = [], []
    prompts = enc.encode_ordinary_batch(['Question: ' + r['prompt'].strip() + '\nAnswer:' for r in rows], num_threads=64)
    targets = enc.encode_ordinary_batch([' ' + r['response'].strip()[:12000] for r in rows], num_threads=64)
    for i, (p, t) in enumerate(zip(prompts, targets)):
        p, t = [K.EOT] + p, t[:MAX_T]
        if len(p) > MAX_P or len(t) < 4:
            continue
        ctx.append((i, p, t)); alone.append((i, [K.EOT], t))
    print('TOKENIZED', len(ctx), round(time.time() - t0), 's', flush=True)
    Backend.configure_performance(True); Backend.enable_fa4()
    torch.backends.cuda.matmul.allow_tf32 = True
    model, c, _ = load_model(a.base, SEQ)[:3]
    model = model.cuda().eval()
    for b in model.blocks:
        b.compile(dynamic=False)
    shadow = K.Shadow(model)
    print('MODEL_READY', round(time.time() - t0), 's', flush=True)
    proj = torch.randn(c.d, 128, device='cuda', generator=torch.Generator('cuda').manual_seed(1)) / c.d ** .5
    print('ROWS', len(rows), 'SCORING', len(ctx), flush=True)
    nll_ctx, emb = run(model, c, shadow, ctx, len(rows), proj)
    nll_alone, _ = run(model, c, shadow, alone, len(rows))
    np.savez(a.out + '.tmp.npz', nll_ctx=nll_ctx, nll_alone=nll_alone, emb=emb)
    os.replace(a.out + '.tmp.npz', a.out + '.npz')
    with open(a.out + '.uids.jsonl', 'w') as s:
        for r in rows:
            s.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('SCORE_DONE', len(rows), float(np.nanmedian(nll_ctx[nll_ctx > 0])), flush=True)


if __name__ == '__main__':
    main()
