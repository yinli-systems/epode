#!/usr/bin/env python3
"""Batched greedy decoding with a KV cache for v12. Prompts of a batch are left-padded with EOT: every pad is its own document, so the
attention masks keep it out, and RoPE is relative, so the shift changes nothing.

usage: kf12_infer.py <ckpt> <cfg> <tokenizer>    compares against recomputation and reports speed
"""
import sys, time
import torch
import keyframe_train_take5_v4 as K
from keyframe_eval_kvfast import KVEngine


@torch.no_grad()
def generate_kv(model, c, enc_ids, prompts, max_new, stop, decode, batch=64):
    torch.backends.cuda.enable_cudnn_sdp(False)      # cuDNN has no engine for this masked prefill on B300
    engine = KVEngine(model, c)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [''] * len(prompts)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        rows = [prompts[i] for i in idx]
        width = max(map(len, rows))
        x = torch.full((len(rows), width), K.EOT, dtype=torch.long, device='cuda')
        for b, r in enumerate(rows):
            x[b, width - len(r):] = torch.tensor(r, device='cuda')
        got = [[] for _ in rows]
        done = [False] * len(rows)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden, state = engine.prefill_chunks(x, max_new, 8)      # the masked prefill is quadratic in memory
            for t in range(max_new):
                token = engine.next_token(hidden)
                values = token.tolist()                     # the only sync of a step
                for b, v in enumerate(values):
                    if not done[b]:
                        if v == K.EOT:
                            done[b] = True
                        else:
                            got[b].append(v)
                if t % 16 == 15:
                    for b in range(len(rows)):
                        if not done[b] and stop in decode(got[b]):
                            done[b] = True
                if all(done) or t == max_new - 1:
                    break
                hidden, state = engine.decode(token[:, None], state)
        for b, i in enumerate(idx):
            out[i] = decode(got[b]).split(stop)[0]
    return out


if __name__ == '__main__':
    import kf12_model as KF
    import keyframe_extreme_backend as backend
    from eval_kf12 import generate_recompute, load
    ckpt, cfg, tokenizer = sys.argv[1:4]
    backend.configure_performance(True); backend.enable_fa4()
    tok = KF.load_tokenizer(tokenizer)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
    model, c = load(ckpt, cfg)
    texts = ['The capital of France is', 'Photosynthesis is the process by which', 'def fibonacci(n):\n', 'Question: What is 12 * 7?\nAnswer:',
             'import numpy as np\n\ndef softmax(x):\n', 'Once upon a time, in a very small town near the river,', '水的化学式是', 'The mitochondria']
    prompts = [[K.EOT] + enc(t) for t in texts]
    with K.Shadow(model).on():
        t0 = time.time(); a = generate_recompute(model, c, enc, prompts, 48, '\u0000', decode); t1 = time.time()
        b = generate_kv(model, c, enc, prompts, 48, '\u0000', decode); t2 = time.time()
        for n in (8, 64):
            torch.cuda.synchronize(); s = time.time()
            generate_kv(model, c, enc, (prompts * 8)[:n], 128, '\u0000', decode, batch=n)
            torch.cuda.synchronize(); print('SPEED batch', n, 'tok/s', round(n * 128 / (time.time() - s)), flush=True)
    same = sum(x == y for x, y in zip(a, b))
    for p, x, y in zip(texts, a, b):
        print('SAME' if x == y else 'DIFF', repr(p[:24]), '|', repr(x[:60]), '|', repr(y[:60]), flush=True)
    print('PARITY', same, 'of', len(a), 'recompute_s', round(t1 - t0, 1), 'kv_s', round(t2 - t1, 1), flush=True)
