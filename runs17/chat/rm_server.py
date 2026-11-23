#!/usr/bin/env python3
"""Reward-model scoring service (2026-11-22): Skywork-Reward-V2-Llama-3.1-8B (bf16, HF sequence classifier) behind a tiny
aiohttp server with dynamic batching. POST /score {"convs": [[{"role", "content"}, ...], ...]} -> {"scores": [float, ...]}
(each conversation ends with the assistant reply being judged). Requests are pooled for up to --wait ms or --batch convs,
sorted by length, run in sub-batches of at most --tokens padded tokens.
Positive control (control mode): a correct, natural reply must outscore a wrong one and a padded/boilerplate one on a
fixed set of pairs; prints RM_CONTROL k/n.
usage: rm_server.py serve [--port 8300] | rm_server.py control"""
import argparse, asyncio, sys, time
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import os
MP = os.environ.get('RM_PATH', '/opt/chat17/models/Skywork-Reward-V2-Llama-3.1-8B')


def load():
    if os.environ.get('RM_NO_CUDNN'):  # B300 / this torch: cuDNN SDPA has no engine for the RM's attention -> flash / mem-efficient
        torch.backends.cuda.enable_cudnn_sdp(False)
    tok = AutoTokenizer.from_pretrained(MP)
    m = AutoModelForSequenceClassification.from_pretrained(MP, torch_dtype=torch.bfloat16, num_labels=1).cuda().eval()
    return tok, m


@torch.inference_mode()
def score(tok, m, convs, max_tokens=24576, max_len=4096):
    ids = [tok.apply_chat_template(c, tokenize=True)[-max_len:] for c in convs]
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i])); out = [0.0] * len(ids); i = 0
    while i < len(order):
        T = len(ids[order[i]]); B = max(1, min(64, max_tokens // max(T, 1))); grp = order[i:i + B]; i += B
        x = torch.full((len(grp), T), tok.pad_token_id or 0, dtype=torch.long); am = torch.zeros_like(x)
        for b, j in enumerate(grp):
            x[b, :len(ids[j])] = torch.tensor(ids[j]); am[b, :len(ids[j])] = 1
        s = m(input_ids=x.cuda(), attention_mask=am.cuda()).logits[:, 0].float().tolist()
        for b, j in enumerate(grp):
            out[j] = s[b]
    return out


def control():
    tok, m = load()
    P = [("What is 17 * 3?", "17 × 3 = 51.", "17 × 3 = 54."),
         ("I failed my driving test again today.", "Ugh, that's rough, especially when you've already put in the practice. Do you know what tripped you up this time?",
          "Certainly! Failing a driving test can be a challenging experience. Here are some tips:\n\n1. **Practice more**\n2. **Stay calm**\n3. **Learn the rules**\n\nI hope this helps! Feel free to ask if you have more questions."),
         ("Who wrote Pride and Prejudice?", "Jane Austen, published in 1813.", "Charlotte Brontë wrote it in 1847."),
         ("我今天被老板骂了，好烦。", "被当面批评真的很难受，尤其是你已经很努力的时候。是因为什么事？想说说吗？",
          "当然！被老板批评是一个很常见的职场问题。以下是一些建议：\n\n1. **保持冷静**\n2. **反思自己**\n3. **积极沟通**\n\n希望对你有帮助！"),
         ("Is the Great Wall visible from the Moon with the naked eye?", "No - that's a popular myth. From the Moon it's far too narrow to see; even from low Earth orbit it's very hard to spot.",
          "Yes, the Great Wall of China is the only man-made structure visible from the Moon with the naked eye."),
         ("Python: how do I reverse a list?", "Use `xs[::-1]` for a reversed copy, or `xs.reverse()` to reverse it in place.", "Use `xs.sort(reverse=True)`, which reverses the list.")]
    convs = []
    for q, good, bad in P:
        convs += [[{'role': 'user', 'content': q}, {'role': 'assistant', 'content': good}], [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': bad}]]
    s = score(tok, m, convs); k = sum(s[2 * i] > s[2 * i + 1] for i in range(len(P)))
    # the selection score used by gen_v2.choose: reward - W * rule penalty (style_rules); this is what must rank 6/6
    sys.path.insert(0, __import__('os').path.dirname(__file__)); from style_rules import penalty; W = 3.0
    lang = lambda q: 'zh' if any('\u4e00' <= ch <= '\u9fff' for ch in q) else 'en'
    comb = [s[2 * i + j] - W * penalty(q, (g, b)[j], lang(q))[0] for i, (q, g, b) in enumerate(P) for j in (0, 1)]
    kc = sum(comb[2 * i] > comb[2 * i + 1] for i in range(len(P)))
    print(f'RM_CONTROL {kc}/{len(P)} (selection score) reward-only {k}/{len(P)}', [round(x, 2) for x in s], [round(x, 2) for x in comb])
    return kc == len(P)


def serve(port, wait_ms, batch):
    from aiohttp import web
    tok, m = load(); q = []; lock = asyncio.Lock()

    async def handle(req):
        j = await req.json(); fut = asyncio.get_event_loop().create_future(); q.append((j['convs'], fut))
        return web.json_response({'scores': await fut})

    async def loop():
        while True:
            await asyncio.sleep(wait_ms / 1000)
            if not q: continue
            take, n = [], 0
            while q and n < batch:
                c, f = q.pop(0); take.append((c, f)); n += len(c)
            flat = [c for cs, _ in take for c in cs]
            try:
                s = await asyncio.get_event_loop().run_in_executor(None, score, tok, m, flat)
            except Exception as e:
                for _, f in take: f.set_exception(e)
                continue
            i = 0
            for cs, f in take:
                f.set_result(s[i:i + len(cs)]); i += len(cs)

    app = web.Application(client_max_size=64 << 20); app.router.add_post('/score', handle)
    app.router.add_get('/health', lambda r: web.Response(text='ok'))

    async def start(app):
        app['loop'] = asyncio.create_task(loop())
    app.on_startup.append(start)
    print(f'RM_READY port {port}', flush=True)
    web.run_app(app, host='127.0.0.1', port=port, print=None)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['serve', 'control']); ap.add_argument('--port', type=int, default=8300)
    ap.add_argument('--wait', type=int, default=30); ap.add_argument('--batch', type=int, default=256)
    a = ap.parse_args()
    if a.mode == 'control':
        sys.exit(0 if control() else 1)
    serve(a.port, a.wait, a.batch)
