#!/usr/bin/env python3
"""OpenAI-compatible streaming completions server for Epode Saga 7B on the Triton decoder, with continuous batching, so the
same serving benchmark (vllm bench serve) can measure it and vLLM / SGLang serving other models under identical requests.

Engine (one thread, the GPU):
  * slots: up to --max-seqs sequences at once, each with its own KV row (per layer (n_kv, max_len, head_dim) bf16) and its
    own write slot (wpos per row; modeling_epode._fused_step with s_w = 1)
  * each iteration: admit waiting requests (one left-padded prefill forward over at most --prefill-tokens prompt tokens,
    KV copied into free rows), then one decode step for all active rows as a CUDA-graph replay of the smallest bucket
    B in {1, 2, 4, ..., max_seqs} >= active rows; active rows are kept at 0..n-1 (a finished row is refilled by the last)
  * greedy decoding (any temperature is served as 0), max_tokens, ignore_eos, eos id 0 (<|eot|>); prompt text is
    tokenized with our tokenizer and BOS (id 0) is prepended as in lm-eval; a token-id list prompt is used as given
HTTP (aiohttp, event-loop thread): POST /v1/completions (stream: one SSE chunk per token like vLLM's server, then a usage
chunk and [DONE]; non-stream: one JSON, plus choices[0].token_ids), GET /v1/models, GET /health.
--fake: no GPU model; a timed stand-in engine (protocol check of the server against the benchmark client).
usage: serve_epode.py --port-dir <dir with modeling_epode.py> --ckpt X.pt [--port 8200] [--max-seqs 64] [--max-len 4352]"""
import argparse, asyncio, json, os, queue, sys, threading, time, uuid

EOS = 0
a = tok = engine = None                                         # set by main()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port-dir', default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--ckpt'); ap.add_argument('--cfg', default='/opt/keyframe-v12-20261106/kf7b65_cfg.json')
    ap.add_argument('--tok', default='/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
    ap.add_argument('--port', type=int, default=8200); ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--max-seqs', type=int, default=64); ap.add_argument('--max-len', type=int, default=4352)
    ap.add_argument('--prefill-tokens', type=int, default=8192); ap.add_argument('--name', default='epode-saga-7b')
    ap.add_argument('--fake', action='store_true')
    return ap.parse_args()


class Req:
    __slots__ = ('ids', 'max_tokens', 'ignore_eos', 'emit', 'gen', 't0')

    def __init__(s, ids, max_tokens, ignore_eos, emit):
        s.ids, s.max_tokens, s.ignore_eos, s.emit, s.gen, s.t0 = ids, max_tokens, ignore_eos, emit, [], time.time()


class Engine:
    def __init__(s, model, max_seqs, max_len, prefill_tokens, ns=None, streams=None, eager=False):
        import torch
        s.torch, s.m, s.S, s.L, s.PT, s.eager = torch, model, max_seqs, max_len, prefill_tokens, eager
        s.q, s.rows, s.n = queue.Queue(), [None] * max_seqs, 0
        if model is None:
            return
        import modeling_epode as ME
        c, dev, dt = model.config, 'cuda', model.head.weight.dtype
        s.ME, s.c = ME, c
        model._fused_prepare(); model._fp8_prepare()
        s.k = [torch.zeros(max_seqs, c.n_kv, max_len, c.head_dim, device=dev, dtype=dt) for _ in model.blocks]
        s.v = [torch.zeros_like(x) for x in s.k]
        s.tok = torch.zeros(max_seqs, 1, device=dev, dtype=torch.long)
        s.pos = torch.zeros(max_seqs, 1, device=dev, dtype=torch.long)
        s.wpos = torch.zeros(max_seqs, device=dev, dtype=torch.long)
        s.pad = torch.zeros(max_seqs, device=dev, dtype=torch.long)
        s.out = torch.zeros(max_seqs, device=dev, dtype=torch.long)
        inv, inv_g = ME._rope(c, c.rope_theta, dev), ME._rope(c, c.rope_theta_global or c.rope_theta, dev)
        s.buckets = sorted({b for b in (1, 2, 4, 8, 16, 32, 64, 128, 256) if b < max_seqs} | {max_seqs})
        s.graphs, s.sts, pool = {}, {}, torch.cuda.graph_pool_handle()
        t0 = time.time()
        with torch.no_grad():
            for B in s.buckets:
                st = dict(k=[x[:B] for x in s.k], v=[x[:B] for x in s.v], tok=s.tok[:B], pos=s.pos[:B], wpos=s.wpos[:B],
                          pad=s.pad[:B], out=s.out[:B], inv=inv, inv_g=inv_g, wmax=max_len - 1,
                          v1=torch.empty(B, c.n_kv, c.head_dim, device=dev, dtype=dt),
                          side=torch.cuda.Stream() if (ME.DECODE_STREAMS if streams is None else streams) else None,
                          ns=ns or max(1, min(-(-max_len // 256), -(-256 // (B * c.n_kv)), 32)))
                s.sts[B] = st
                side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    model._fused_step(st)                        # warm-up / Triton compile
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    model._fused_step(st)
                s.graphs[B] = g
            for x in (s.tok, s.pos, s.wpos, s.out):
                x.zero_()
            torch.cuda.synchronize()
        print('ENGINE graphs for buckets %s captured in %.1f s' % (s.buckets, time.time() - t0), flush=True)

    def submit(s, r):
        s.q.put(r)

    def bucket(s, n):
        return next(b for b in s.buckets if b >= n)

    def finish(s, r, reason):
        r.emit((None, reason))

    def run(s):
        import traceback
        torch = s.torch
        while True:
            batch, ntok = [], 0
            while s.n + len(batch) < s.S:                          # admit: block only when idle
                try:
                    r = s.q.get(block=(s.n == 0 and not batch))
                except queue.Empty:
                    break
                batch.append(r); ntok += len(r.ids)
                if ntok >= s.PT or s.q.empty():
                    break
            try:
                with torch.no_grad():
                    if batch:
                        s.prefill(batch)
                    if s.n:
                        s.decode()
            except Exception:                                      # fail the requests in flight instead of hanging them
                traceback.print_exc()
                for r in [x for x in s.rows[:s.n] if x is not None] + [x for x in batch if not x.gen]:
                    r.emit((None, 'error')); r.emit(None)
                s.rows, s.n = [None] * s.S, 0

    def prefill(s, batch):
        torch = s.torch
        if s.m is None:                                          # --fake: 2 ms per prompt, first token = 100
            time.sleep(0.002 * len(batch))
            s.free([s.admit_row(r, 100) for r in batch])
            return
        T = max(len(r.ids) for r in batch)
        X = torch.zeros(len(batch), T, dtype=torch.long); am = torch.zeros_like(X)
        for i, r in enumerate(batch):
            X[i, T - len(r.ids):] = torch.tensor(r.ids); am[i, T - len(r.ids):] = 1
        o = s.m(input_ids=X.cuda(), attention_mask=am.cuda(), use_cache=True, logits_to_keep=1)
        first = o.logits[:, -1].argmax(-1)
        rows = []
        for i, r in enumerate(batch):
            row, n = s.n + i, len(r.ids)
            for li, lay in enumerate(o.past_key_values.layers):
                s.k[li][row, :, :n] = lay.keys[i, :, T - n:]
                s.v[li][row, :, :n] = lay.values[i, :, T - n:]
            rows.append((row, n))
        ri = torch.tensor([x[0] for x in rows], device='cuda'); ln = torch.tensor([x[1] for x in rows], device='cuda')
        s.tok[ri, 0] = first; s.pos[ri, 0] = ln; s.wpos[ri] = ln; s.pad[ri] = 0
        del o
        s.free([s.admit_row(r, t) for r, t in zip(batch, first.tolist())])   # rows of the whole batch first, then frees

    def admit_row(s, r, t):
        """put r into row s.n with its first token; returns the row if r is already finished, else None"""
        row = s.n; s.rows[row] = r; s.n += 1
        r.gen.append(t)
        done = len(r.gen) >= r.max_tokens or (t == EOS and not r.ignore_eos)
        r.emit((t, None if not done else ('stop' if t == EOS and not r.ignore_eos else 'length')))
        return row if done else None

    def decode(s):
        if s.m is None:
            time.sleep(0.003); toks = [101] * s.n
        else:
            if s.eager:
                s.m._fused_step(s.sts[s.bucket(s.n)])
            else:
                s.graphs[s.bucket(s.n)].replay()
            toks = s.out[:s.n].tolist()
        done = []
        for row in range(s.n):
            r, t = s.rows[row], toks[row]
            r.gen.append(t)
            full = len(r.ids) + len(r.gen) >= s.L - 1
            fin = None
            if t == EOS and not r.ignore_eos:
                fin = 'stop'
            elif len(r.gen) >= r.max_tokens or full:
                fin = 'length'
            r.emit((t, fin))
            if fin:
                done.append(row)
        if done:
            s.free(done)

    def free(s, rows):
        """remove finished rows, moving the last active row into each freed one (KV prefix, token, positions)"""
        for row in sorted((x for x in rows if x is not None), reverse=True):
            s.rows[row].emit(None)
            last = s.n - 1
            if row != last and s.m is not None:
                n = int(s.wpos[last].item())
                for li in range(len(s.k)):
                    s.k[li][row, :, :n] = s.k[li][last, :, :n]
                    s.v[li][row, :, :n] = s.v[li][last, :, :n]
                for x in (s.tok, s.pos, s.wpos, s.pad):
                    x[row] = x[last]
            s.rows[row] = s.rows[last]; s.rows[last] = None; s.n -= 1


def build_model(a):
    if a.fake:
        return None
    sys.path.insert(0, a.port_dir); import modeling_epode  # noqa: F401  (the port, before lm_eval17 imports one)
    sys.path.insert(1, '/opt/keyframe-v12-20261106')
    import torch
    torch.backends.cuda.enable_cudnn_sdp(False)
    import lm_eval17
    m = lm_eval17.build_direct(a.ckpt, a.cfg).eval()
    with torch.no_grad():                                       # Triton compile of the prefill shapes the benchmark uses
        for b, n in ((1, 32), (1, 513), (4, 513), (8, 513), (1, 3585), (8, 3585)):
            m(input_ids=torch.randint(1000, 30000, (b, n), device='cuda'), use_cache=True, logits_to_keep=1)
    return m




from aiohttp import web


async def completions(request):
    body = await request.json()
    prompt = body.get('prompt', '')
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], list):
        prompt = prompt[0]
    ids = list(prompt) if isinstance(prompt, list) else [EOS] + tok(prompt, add_special_tokens=False)['input_ids']
    max_tokens = int(body.get('max_tokens') or 16)
    if len(ids) + 1 >= a.max_len:
        return web.json_response({'error': {'message': 'prompt of %d tokens exceeds max_len %d' % (len(ids), a.max_len)}}, status=400)
    loop = asyncio.get_running_loop(); qq = asyncio.Queue()
    r = Req(ids, max_tokens, bool(body.get('ignore_eos', False)), lambda x: loop.call_soon_threadsafe(qq.put_nowait, x))
    engine.submit(r)
    rid, created, model = 'cmpl-' + uuid.uuid4().hex[:16], int(time.time()), body.get('model', a.name)
    usage = lambda: {'prompt_tokens': len(ids), 'completion_tokens': len(r.gen), 'total_tokens': len(ids) + len(r.gen)}
    if body.get('stream'):
        resp = web.StreamResponse(headers={'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache'})
        await resp.prepare(request)
        while True:
            item = await qq.get()
            if item is None:
                break
            t, fin = item
            if t is None:
                if fin == 'error':
                    break
                continue
            chunk = {'id': rid, 'object': 'text_completion', 'created': created, 'model': model,
                     'choices': [{'index': 0, 'text': tok.decode([t]), 'logprobs': None, 'finish_reason': fin}]}
            await resp.write(b'data: ' + json.dumps(chunk).encode() + b'\n\n')
        if (body.get('stream_options') or {}).get('include_usage', True):
            await resp.write(b'data: ' + json.dumps({'id': rid, 'object': 'text_completion', 'created': created, 'model': model,
                                                     'choices': [], 'usage': usage()}).encode() + b'\n\n')
        await resp.write(b'data: [DONE]\n\n')
        await resp.write_eof()
        return resp
    fin = None
    while True:
        item = await qq.get()
        if item is None:
            break
        if item[1]:
            fin = item[1]
    return web.json_response({'id': rid, 'object': 'text_completion', 'created': created, 'model': model, 'usage': usage(),
                              'prompt_token_ids': ids,
                              'choices': [{'index': 0, 'text': tok.decode(r.gen), 'token_ids': r.gen, 'logprobs': None,
                                           'finish_reason': fin}]})


async def models(request):
    return web.json_response({'object': 'list', 'data': [{'id': a.name, 'object': 'model', 'owned_by': 'epode', 'max_model_len': a.max_len}]})


async def health(request):
    return web.Response(text='ok')


def main():
    global a, tok, engine
    from transformers import PreTrainedTokenizerFast
    a = parse_args()
    tok = PreTrainedTokenizerFast(tokenizer_file=a.tok, bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
    engine = Engine(build_model(a), a.max_seqs, a.max_len, a.prefill_tokens)
    threading.Thread(target=engine.run, daemon=True).start()
    app = web.Application(client_max_size=64 * 2 ** 20)
    app.add_routes([web.post('/v1/completions', completions), web.get('/v1/models', models), web.get('/health', health)])
    print('SERVER_READY port %d max_seqs %d max_len %d fake %s' % (a.port, a.max_seqs, a.max_len, a.fake), flush=True)
    web.run_app(app, host=a.host, port=a.port, print=None, access_log=None)


if __name__ == '__main__':
    main()
