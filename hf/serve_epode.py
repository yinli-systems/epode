#!/usr/bin/env python3
"""OpenAI-compatible streaming completions server for Epode Saga 7B on the Triton decoder, with continuous batching, so the
same serving benchmark (vllm bench serve) can measure it and vLLM / SGLang serving other models under identical requests.

Engine (one thread, the GPU):
  * slots: up to --max-seqs sequences at once, each with its own KV row (per layer (n_kv, max_len, head_dim) bf16) and its
    own write slot (wpos per row; modeling_epode._fused_step with s_w = 1)
  * each iteration: admit waiting requests (one left-padded prefill forward over at most --prefill-tokens prompt tokens,
    KV copied into free rows; with --mixed (default) small admissions run inside the decode step, see MixedStep), then one decode step for all active rows as a CUDA-graph replay of the smallest bucket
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
    ap.add_argument('--chunk', type=int, default=8192, help='chunked prefill token budget per iteration (0: off); 8192 from the '
                    '2048-16384 sweep of 2026-11-14 (reports/fused_moe_7b.md)')
    ap.add_argument('--graph-prefill', type=int, default=0, help='1: prompts up to max_len prefilled as CUDA-graph replays')
    ap.add_argument('--mixed', type=int, default=1, help='1 (default since round 3d): small admissions (<= --mixed-max prompt tokens) '
                    'are prefilled inside the decode step; 0: separate prefill (rounds 1-3c)')
    ap.add_argument('--mixed-max', type=int, default=2048, help='prompt tokens per mixed step at most (larger admissions: separate prefill)')
    return ap.parse_args()


class Req:
    __slots__ = ('ids', 'max_tokens', 'ignore_eos', 'emit', 'gen', 't0', 't_pf', 't_first', 'cancel')

    def __init__(s, ids, max_tokens, ignore_eos, emit):
        s.ids, s.max_tokens, s.ignore_eos, s.emit, s.gen, s.t0 = ids, max_tokens, ignore_eos, emit, [], time.time()
        s.t_pf = s.t_first = None                                # prefill start, first token (server clock)
        s.cancel = False                                         # set by the HTTP side when a stop string appeared


class SlotCache:
    """KV 'cache' for GraphPrefill: each layer's K/V of the prompt go straight into the engine's static rows (row = a device
    tensor, so a captured graph serves every row); attention then sees only the prompt itself (no past)."""
    def __init__(s, K, V, row, T):
        s.K, s.V, s.row, s.T = K, V, row, T

    def update(s, k, v, layer):                                  # k, v (1, n_kv, T, D) bf16
        s.K[layer][:, :, :s.T].index_copy_(0, s.row, k)
        s.V[layer][:, :, :s.T].index_copy_(0, s.row, v)
        return k, v


class GraphPrefill:
    """One prompt's prefill as a CUDA-graph replay (round 3d): the fused prefill forward of EpodeForCausalLM (same kernels)
    over a token bucket T >= prompt length (the prompt right-padded: causal attention keeps the real rows exact; the pad
    rows' K/V land beyond the prompt, where decode masks them until it overwrites them), K/V written into the engine row,
    the head only for the last real token, and the row's first token / positions set inside the graph. The eager prefill
    of a 512-token prompt is ~20 ms, mostly the host launching ~3,700 kernels; a replay is one launch."""
    def __init__(g, m, K, V, tok, pos, wpos, pad, maxT):
        import torch, modeling_epode as ME
        g.torch, g.ME, g.m, g.c = torch, ME, m, m.config
        g.K, g.V, g.tok, g.pos, g.wpos, g.pad = K, V, tok, pos, wpos, pad
        g.buckets = sorted({b for b in (32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096) if b < maxT} | {maxT})
        dev = 'cuda'
        g.ids = torch.zeros(1, maxT, device=dev, dtype=torch.long)
        g.posb = torch.arange(maxT, device=dev)[None]
        g.row = torch.zeros(1, device=dev, dtype=torch.long)
        g.last = torch.zeros(1, device=dev, dtype=torch.long)
        g.first = torch.zeros(1, device=dev, dtype=torch.long)
        g.zero = torch.zeros(1, device=dev, dtype=torch.long)
        c = g.c
        g.inv, g.inv_g = ME._rope(c, c.rope_theta, dev), ME._rope(c, c.rope_theta_global or c.rope_theta, dev)
        g.graphs, pool = {}, torch.cuda.graph_pool_handle()
        t0 = time.time()
        with torch.no_grad():
            for T in g.buckets:
                side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    g.core(T)                                    # warm-up / Triton compile
                torch.cuda.current_stream().wait_stream(side)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, pool=pool):
                    g.core(T)
                g.graphs[T] = gr
            for x in (tok, pos, wpos, pad):
                x.zero_()
            torch.cuda.synchronize()
        print('ENGINE prefill graphs for buckets %s captured in %.1f s' % (g.buckets, time.time() - t0), flush=True)

    def core(g, T):
        """EpodeForCausalLM.forward (FUSED_PREFILL branch, B = 1, no padding mask) on g.ids[:, :T], then the engine row"""
        torch, ME, m, c = g.torch, g.ME, g.m, g.c
        ids, pos = g.ids[:, :T], g.posb[:, :T]
        mask = ME._FlashMask(None, T)
        cache = SlotCache(g.K, g.V, g.row, T)
        xf = (m.emb(ids).float() * (c.d ** .5)).reshape(T, c.d)
        h16 = torch.empty(T, c.d, device=xf.device, dtype=m.head.weight.dtype)
        ME._k_rms[(T,)](xf, xf, m.blocks[0].n1.weight, xf, xf, h16, ME._EPS, D=c.d, HAS_A=False, OUT32=False, OUT16=True)
        v1 = None
        for i, b in enumerate(m.blocks):
            nw = m.blocks[i + 1].n1.weight if i + 1 < len(m.blocks) else m.norm.weight
            xf, v1, h16 = b.forward_handoff(xf, h16, nw, pos, g.inv_g if b.is_global else g.inv, mask, v1, cache, (1, T, c.d))
        z = ME.lin(h16.index_select(0, g.last), m.head.weight)              # (1, V): the last real token only
        logits = torch.empty(z.shape, device=z.device, dtype=torch.float32)
        ME._k_softcap[(ME.triton.cdiv(z.numel(), 4096),)](z, logits, float(c.softcap), z.numel(), BLOCK=4096)
        first = logits.argmax(-1)
        n = g.last + 1
        g.first.copy_(first)
        g.tok.index_copy_(0, g.row, first[:, None]); g.pos.index_copy_(0, g.row, n[:, None])
        g.wpos.index_copy_(0, g.row, n); g.pad.index_copy_(0, g.row, g.zero)

    def bucket(g, n):
        return next((b for b in g.buckets if b >= n), None)

    def run(g, ids, row):
        """prefill prompt ids into engine row `row`; returns the first token as a device tensor (no host sync)"""
        torch, n = g.torch, len(ids)
        T = g.bucket(n)
        g.ids[0, :n].copy_(torch.tensor(ids), non_blocking=False)
        if T > n:
            g.ids[0, n:T].zero_()
        g.row.fill_(row); g.last.fill_(n - 1)
        g.graphs[T].replay()
        return g.first.clone()


class MixedStep:
    """Prefill fused with the decode step (round 3d): the B active rows' decode step and the new prompts' prefill share one
    pass over the FFN weights. Per layer: decode attention of the B rows (the kernels of _fused_step) and prefill attention
    of each prompt (Attn._forward_fused, K/V straight into its engine row), then one RMSNorm -> MoE (or MLP) -> combine over
    all B + sum(T) rows: the expert weights are read once for both (a 512-token prefill alone is ~18 ms of GPU time, mostly
    the expert GEMMs; 16 decode rows added to them cost ~0.1 ms per layer instead of ~0.3 ms on their own). Eager (shapes
    vary); its ~1,100 launches overlap the GPU work. Decode rows get the same tokens as the decode step up to reduction
    order in the FFN GEMMs (more rows); prompts as the eager prefill."""
    def __init__(x, m, eng):
        import torch, modeling_epode as ME
        x.torch, x.ME, x.m, x.c, x.e = torch, ME, m, m.config, eng
        c = x.c
        x.inv, x.inv_g = ME._rope(c, c.rope_theta, 'cuda'), ME._rope(c, c.rope_theta_global or c.rope_theta, 'cuda')

    def ffn(x, b, xf, h32, h16, nw, hn):
        """block tail on all rows: xf += FFN(norm2(xf)) (in place), hn = bf16(norm with weight nw of xf)"""
        ME, N, D = x.ME, xf.size(0), x.c.d
        if b.is_moe:
            f = b.ffn
            if N <= (ROUTED_MAX_FP8 if ME.FP8 else ROUTED_MAX):      # FP8: routed experts read the 8-bit weights
                out, wt = ME._moe_routed(f, h32, h16)
            else:
                out, wt = ME._moe_grouped_triton(f, h32, h16, MIXED_TCFG)
            sh = ME._mlp_fused(f.shared, h16)
            ME._k_combine[(N,)](out, wt, sh, xf, nw, xf, hn, xf, wt, ME._EPS, D=D, K=x.c.moe_top_k, RESID=True, HAS_INV=False)
        else:
            ME._k_rms[(N,)](xf, ME._mlp_fused(b.ffn, h16), nw, xf, xf, hn, ME._EPS, D=D, HAS_A=True, OUT32=False, OUT16=True)

    def run(x, B, prompts, rows):
        """decode step of rows 0..B-1 and prefill of `prompts` (lists of ids) into `rows`; returns (B next tokens, first
        tokens) as one device tensor (no host sync)"""
        torch, ME, m, c, e = x.torch, x.ME, x.m, x.c, x.e
        st = e.sts[e.bucket(B)]
        D, HQ, HK, HD, NS = c.d, c.n_head, c.n_kv, c.head_dim, st['ns']
        tok, pos, wpos, pad, v1d = e.tok[:B], e.pos[:B], e.wpos[:B], e.pad[:B], st['v1'][:B]
        Ts = [len(p) for p in prompts]
        N = B + sum(Ts)
        offs = [B + sum(Ts[:i]) for i in range(len(Ts))]
        dev = 'cuda'
        xf = torch.empty(N, D, device=dev, dtype=torch.float32)
        h16 = torch.empty(N, D, device=dev, dtype=torch.bfloat16)
        ME._k_embed_rms[(B,)](tok, m.emb.weight, m.blocks[0].n1.weight, xf, h16, float(D ** .5), ME._EPS, D=D)
        ids = torch.tensor([t for p in prompts for t in p], device=dev)
        xf[B:] = m.emb(ids).float() * (D ** .5)
        ME._k_rms[(N - B,)](xf[B:], xf[B:], m.blocks[0].n1.weight, xf[B:], xf[B:], h16[B:], ME._EPS, D=D, HAS_A=False, OUT32=False, OUT16=True)
        pp = [torch.arange(T, device=dev)[None] for T in Ts]
        rt = [torch.tensor([r], device=dev) for r in rows]
        masks = [ME._FlashMask(None, T) for T in Ts]
        v1p = [None] * len(Ts)
        o = torch.empty(N, D, device=dev, dtype=torch.bfloat16)
        h32 = torch.empty_like(xf)
        hb = torch.empty_like(h16); hn = torch.empty_like(h16)
        for i, b in enumerate(m.blocks):
            a = b.attn
            kc, vc = e.k[i][:B], e.v[i][:B]
            if B:                                                  # decode attention, as _fused_step (s_w = 1)
                qkv = ME._lin(h16[:B], a._wqkv, getattr(a, '_qkv8', None))
                q = torch.empty(B, HQ, HD, device=dev, dtype=torch.bfloat16)
                ME._k_prep[(B, HQ + 2 * HK)](qkv, a.qn.weight, a.kn.weight, pos, st['inv_g'] if b.is_global else st['inv'],
                                             a.lam if a.lam is not None else a.qn.weight, v1d, q, kc, vc, wpos,
                                             kc.stride(0), kc.stride(1), ME._EPS, 1, HQ=HQ, HK=HK, HD=HD, FIRST=i == 0)
                op = torch.empty(B * HQ * NS, HD, device=dev, dtype=torch.float32)
                mp = torch.empty(B * HQ * NS, device=dev, dtype=torch.float32)
                lp = torch.empty(B * HQ * NS, device=dev, dtype=torch.float32)
                ME._k_attn[(B, HK, NS)](q, kc, vc, pad, wpos, op, mp, lp, kc.stride(0), kc.stride(1), HD ** -0.5, c.window, 1,
                                        HK=HK, G=HQ // HK, GP=max(16, HQ // HK), HD=HD, BN=64, NS=NS, LOCAL=not b.is_global, num_warps=4)
                y = torch.empty(B, HQ * HD, device=dev, dtype=torch.bfloat16)
                ME._k_attn_out[(B, HQ)](op, mp, lp, qkv, y, HQ=HQ, HK=HK, HD=HD, NS=NS, NSP=max(2, ME._np2(NS)))
                o[:B] = ME._lin(y, a.wo.weight, getattr(a, '_wo8', None))
            for j, T in enumerate(Ts):                             # prefill attention per prompt, K/V into its row
                s0 = offs[j]
                oa, v1p[j] = a(h16[s0:s0 + T].view(1, T, D), pp[j], x.inv_g if b.is_global else x.inv, masks[j], v1p[j],
                               SlotCache(e.k, e.v, rt[j], T))
                o[s0:s0 + T] = oa.view(T, D)
            nw = m.blocks[i + 1].n1.weight if i + 1 < len(m.blocks) else m.norm.weight
            ME._k_rms[(N,)](xf, o, b.n2.weight, xf, h32, hb, ME._EPS, D=D, HAS_A=True, OUT32=b.is_moe, OUT16=True)
            x.ffn(b, xf, h32, hb, nw, hn)
            h16, hn = hn, h16
        res = []
        if B:                                                      # decode rows: as _fused_step
            nxt = torch.nn.functional.linear(h16[:B], m.head.weight).argmax(-1)
            e.out[:B].copy_(nxt); tok.copy_(nxt[:, None]); pos.add_(1); wpos.add_(1); wpos.clamp_(max=e.L - 1)
            res.append(nxt)
        last = torch.tensor([s0 + T - 1 for s0, T in zip(offs, Ts)], device=dev)
        z = ME.lin(h16.index_select(0, last), m.head.weight)
        logits = torch.empty(z.shape, device=dev, dtype=torch.float32)
        ME._k_softcap[(ME.triton.cdiv(z.numel(), 4096),)](z, logits, float(c.softcap), z.numel(), BLOCK=4096)
        first = logits.argmax(-1)
        ri = torch.tensor(rows, device=dev); ln = torch.tensor(Ts, device=dev)
        e.tok[ri, 0] = first; e.pos[ri, 0] = ln; e.wpos[ri] = ln; e.pad[ri] = 0
        res.append(first)
        return torch.cat(res)


# mixed step experts (tools/fastmoe/mixed_sweep.py, B = 16, 2026-11-14): bf16 routed (decode kernels) up to 384 rows (256 +
# 16: 14.7 ms per iteration vs 14.8 grouped), above that grouped tiles BM 32 / N 128 / K 64 (512 + 16: 17.2 vs 18.2 routed,
# 20.9 with the 16k-token default tiles; 1024 + 16: 22.6 vs 28.7 routed); FP8: routed up to 1024 rows (8-bit expert weights)
ROUTED_MAX = int(os.environ.get('EPODE_SERVE_ROUTED_MAX', '384'))
ROUTED_MAX_FP8 = int(os.environ.get('EPODE_SERVE_ROUTED_MAX_FP8', '1024'))
MIXED_TCFG = dict(BM=32, BNU=128, BND=128, BK=64, WU=4, WD=4, SU=3, SD=3)


class Engine:
    def __init__(s, model, max_seqs, max_len, prefill_tokens, ns=None, streams=None, eager=False, chunk=0, gprefill=False, mixed=False, mixed_max=2048):
        """chunk > 0: chunked prefill with a token budget per iteration (decode rows count first, the rest goes to prompt
        tokens; a prompt longer than the rest is prefilled over several iterations on its own KV cache); 0: whole
        prompts, up to prefill_tokens per admission batch (rounds 1-3)."""
        import collections, torch
        s.torch, s.m, s.S, s.L, s.PT, s.eager, s.C = torch, model, max_seqs, max_len, prefill_tokens, eager, chunk
        s.q, s.rows, s.n = queue.Queue(), [None] * max_seqs, 0
        s.wait, s.pf, s.done_stats = collections.deque(), None, []
        s.gp = s.mx = None
        s.MX = mixed_max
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
        s.gp = GraphPrefill(model, s.k, s.v, s.tok, s.pos, s.wpos, s.pad, max_len) if gprefill else None
        s.mx = MixedStep(model, s) if mixed else None

    def submit(s, r):
        s.q.put(r)

    def bucket(s, n):
        return next(b for b in s.buckets if b >= n)

    def finish(s, r, reason):
        r.emit((None, reason))

    def run(s):
        if s.C:
            return s.run_chunked()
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

    def run_chunked(s):
        """decode first, then prompt tokens up to the budget s.C - active rows (whole short prompts batched; one long
        prompt advanced by one chunk on its own DynamicCache)"""
        import traceback
        torch = s.torch
        while True:
            idle = s.n == 0 and s.pf is None and not s.wait
            while True:
                try:
                    s.wait.append(s.q.get(block=idle)); idle = False
                except queue.Empty:
                    break
            try:
                with torch.no_grad():
                    if s.mx is not None and s.n and s.pf is None and s.wait and s.n < s.S:
                        # small admissions (all waiting prompts that fit the budget, <= --mixed-max tokens): prefill fused
                        # with the decode step; larger ones (bursts) keep the separate batched prefill, cheaper per token
                        k, ntok = 0, 0
                        while k < len(s.wait) and s.n + k < s.S and ntok + len(s.wait[k].ids) <= s.C - s.n:
                            ntok += len(s.wait[k].ids); k += 1
                        if 0 < ntok <= s.MX:
                            batch = [s.wait.popleft() for _ in range(k)]
                            for r in batch:
                                r.t_pf = time.time()
                            s.mixed(batch)
                            continue
                    if s.n:
                        s.decode()
                    budget = s.C - s.n
                    if s.pf is not None:
                        s.prefill_chunk(budget)
                    elif s.wait and s.n < s.S:
                        if len(s.wait[0].ids) > budget:
                            r = s.wait.popleft(); r.t_pf = time.time()
                            s.pf = dict(r=r, cache=None, done=0); s.prefill_chunk(budget)
                        else:
                            batch, ntok = [], 0
                            while s.wait and s.n + len(batch) < s.S and ntok + len(s.wait[0].ids) <= budget:
                                r = s.wait.popleft(); r.t_pf = time.time(); batch.append(r); ntok += len(r.ids)
                            s.prefill(batch)
            except Exception:
                traceback.print_exc()
                for r in [x for x in s.rows[:s.n] if x is not None] + ([s.pf['r']] if s.pf else []):
                    r.emit((None, 'error')); r.emit(None)
                s.rows, s.n, s.pf = [None] * s.S, 0, None

    def prefill_chunk(s, budget):
        """advance the chunked prompt s.pf by up to budget tokens; on its last chunk copy its KV into a free row"""
        torch, p = s.torch, s.pf
        if s.n >= s.S:
            return
        if s.m is None:                                          # --fake: whole prompt at once
            s.pf = None; s.prefill([p['r']]); return
        r, i0 = p['r'], p['done']
        i1 = min(len(r.ids), i0 + max(budget, 256))
        x = torch.tensor([r.ids[i0:i1]], device='cuda')
        o = s.m(input_ids=x, attention_mask=torch.ones(1, i1, device='cuda', dtype=torch.long), past_key_values=p['cache'],
                use_cache=True, logits_to_keep=1)
        p['cache'], p['done'] = o.past_key_values, i1
        if i1 < len(r.ids):
            return
        n, row = len(r.ids), s.n
        for li, lay in enumerate(o.past_key_values.layers):
            s.k[li][row, :, :n] = lay.keys[0]
            s.v[li][row, :, :n] = lay.values[0]
        first = int(o.logits[0, -1].argmax())
        s.tok[row, 0] = first; s.pos[row, 0] = n; s.wpos[row] = n; s.pad[row] = 0
        s.pf = None
        s.free([s.admit_row(r, first)])

    def stats(s, reset=False):
        import statistics
        d = s.done_stats
        if reset:
            s.done_stats = []
        if not d:
            return {'requests': 0}
        q = sorted(x[0] for x in d); f = sorted(x[1] for x in d)
        pct = lambda v, k: round(v[min(len(v) - 1, int(k / 100 * len(v)))], 2)
        return {'requests': len(d), 'queue_ms_p50': pct(q, 50), 'queue_ms_p95': pct(q, 95), 'queue_ms_p99': pct(q, 99),
                'server_ttft_ms_p50': pct(f, 50), 'server_ttft_ms_p95': pct(f, 95), 'server_ttft_ms_p99': pct(f, 99),
                'queue_ms_mean': round(statistics.mean(q), 2)}

    def prefill(s, batch):
        torch = s.torch
        for r in batch:
            if r.t_pf is None:
                r.t_pf = time.time()
        if s.m is None:                                          # --fake: 2 ms per prompt, first token = 100
            time.sleep(0.002 * len(batch))
            s.free([s.admit_row(r, 100) for r in batch])
            return
        if s.gp is not None and all(len(r.ids) <= s.gp.buckets[-1] for r in batch):   # one graph replay per prompt
            firsts = torch.cat([s.gp.run(r.ids, s.n + i) for i, r in enumerate(batch)]).tolist()
            s.free([s.admit_row(r, t) for r, t in zip(batch, firsts)])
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
        r.t_first = time.time()
        s.done_stats.append((1000 * ((r.t_pf or r.t_first) - r.t0), 1000 * (r.t_first - r.t0)))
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
        done = s.emit_decode(toks)
        if done:
            s.free(done)

    def mixed(s, batch):
        """one MixedStep: decode of the active rows + prefill of batch into the next rows"""
        B = s.n
        res = s.mx.run(B, [r.ids for r in batch], list(range(B, B + len(batch)))).tolist()
        done = s.emit_decode(res[:B])                              # rows stay in place until the free below
        done += [s.admit_row(r, t) for r, t in zip(batch, res[B:])]
        s.free(done)

    def emit_decode(s, toks):
        done = []
        for row in range(len(toks)):
            r, t = s.rows[row], toks[row]
            r.gen.append(t)
            full = len(r.ids) + len(r.gen) >= s.L - 1
            fin = None
            if (t == EOS and not r.ignore_eos) or r.cancel:
                fin = 'stop'
            elif len(r.gen) >= r.max_tokens or full:
                fin = 'length'
            r.emit((t, fin))
            if fin:
                done.append(row)
        return done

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
    stop = body.get('stop') or []                                  # stop strings (lm-eval's `until`), as vLLM: the text
    stop = [stop] if isinstance(stop, str) else [x for x in stop if x]   # ends before the first one, finish_reason 'stop'
    fin, cut = None, None
    while True:
        item = await qq.get()
        if item is None:
            break
        if item[1]:
            fin = item[1]
        if stop and cut is None and item[0] is not None:            # tail window: a stop string may span a few tokens
            tail = tok.decode(r.gen[-12:])
            if any(x in tail for x in stop):
                r.cancel = True; cut = True
    gen = r.gen[:r.gen.index(EOS)] if (EOS in r.gen and not r.ignore_eos) else r.gen   # EOS not in the text, as vLLM
    text = tok.decode(gen)
    if stop:
        hits = [text.find(x) for x in stop if x in text]
        if hits:
            text, fin = text[:min(hits)], 'stop'
    return web.json_response({'id': rid, 'object': 'text_completion', 'created': created, 'model': model, 'usage': usage(),
                              'prompt_token_ids': ids,
                              'choices': [{'index': 0, 'text': text, 'token_ids': r.gen, 'logprobs': None,
                                           'finish_reason': fin}]})


async def models(request):
    return web.json_response({'object': 'list', 'data': [{'id': a.name, 'object': 'model', 'owned_by': 'epode', 'max_model_len': a.max_len}]})


async def health(request):
    return web.Response(text='ok')


async def stats(request):
    """server-side queue time (arrival -> prefill start) and TTFT percentiles of the requests since the last reset"""
    return web.json_response(engine.stats(reset=request.query.get('reset') == '1'))


def main():
    global a, tok, engine
    from transformers import PreTrainedTokenizerFast
    a = parse_args()
    tok = PreTrainedTokenizerFast(tokenizer_file=a.tok, bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
    engine = Engine(build_model(a), a.max_seqs, a.max_len, a.prefill_tokens, chunk=a.chunk, gprefill=bool(a.graph_prefill), mixed=bool(a.mixed), mixed_max=a.mixed_max)
    threading.Thread(target=engine.run, daemon=True).start()
    app = web.Application(client_max_size=64 * 2 ** 20)
    app.add_routes([web.post('/v1/completions', completions), web.get('/v1/models', models), web.get('/health', health),
                    web.get('/stats', stats)])
    print('SERVER_READY port %d max_seqs %d max_len %d chunk %d graph_prefill %d mixed %d fake %s' % (a.port, a.max_seqs, a.max_len, a.chunk, a.graph_prefill, a.mixed, a.fake), flush=True)
    web.run_app(app, host=a.host, port=a.port, print=None, access_log=None)


if __name__ == '__main__':
    main()
