#!/usr/bin/env python3
"""[layer_redundancy copy of fast_mc.py; diff in fast_mc_multi.diff]
Requests are built once, the model is loaded once, then every variant of --variants (JSON list of {"name", "spec"}; spec = an
lr_common / lr_merge variant: drop, zero_attn, zero_ffn, zero_shared, zero_routed, merge) is applied in place, scored exactly as
fast_mc scores a model (same requests, batches, metrics), measured on held-out BPB (--bpb-docs per domain, trainer KF_VAL text
protocol) and undone. One JSON line per variant in --out; variants already there are skipped, so a list can be run in <= 20 min
pieces (--max-seconds: no new variant after that many seconds).

Full-set lm-eval multiple-choice scoring on our fused inference engine (2026-11-22).

Requests, few-shot contexts (seed 1234) and metrics come from lm-eval 0.4.13 itself (TaskManager with evals17/tasks,
build_all_requests, process_results), tokenised like lm-eval's HFLM with our tokenizer (trailing spaces of the context move
to the continuation, no BOS; an empty context gets the end-of-text token), so the numbers are those of fulleval7b.py.
Only the log-likelihood computation differs:
  * the model is the HF EpodeForCausalLM (lm_eval17.build_direct, the model fulleval7b.py scores) on its fused Triton
    prefill path (band-limited flash attention, fused MoE, ~94k tokens/s on an RTX PRO 6000), right-padded batches;
  * a context whose continuations are all ONE token (MMLU " A".." D", MMLU-Pro " A".." J", BoolQ, ...) is run once and
    every option is read from its last position (lm-eval runs it once per option: 4x for MMLU, 10x for MMLU-Pro);
  * logits only at the positions that are scored.
Positive control (scorer17 rule): x14m must reproduce its lm-eval rows (avg8 70.63, MMLU 54.80, MMLU-Pro 32.22).
usage: fast_mc.py --ckpt X.f16.pt --out res.json [--tasks t,..] [--fewshot mmlu:5,leaderboard_mmlu_pro:5] [--budget 65536]
"""
import argparse, collections, json, math, os, sys, time
os.environ['TOKENIZERS_PARALLELISM'] = 'true'          # batch tokenisation on all cores (set before tokenizers loads)
sys.path.insert(0, '/opt/keyframe-v12-20261106')
sys.path.insert(0, os.environ.get('FASTMC_ENGINE', '/opt/ev/fused'))   # latest fused hf/modeling_epode.py (Mac repo), not the older hf17 copy
import numpy as np, torch
import torch.nn.functional as F

R = '/opt/keyframe-v12-20261106'
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
DEFAULT = ','.join(A8 + ['copa', 'truthfulqa_mc2', 'mmlu', 'leaderboard_mmlu_pro'])
SEQ = 4096


def leaves(d, out):
    from lm_eval.api.task import Task
    for k, v in d.items():
        if isinstance(v, Task):
            out[v.config.task] = v
        elif isinstance(v, dict):
            leaves(v, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='/opt/saga_import/x24q/x24q.f16.pt'); ap.add_argument('--out', required=True)
    ap.add_argument('--variants', required=True); ap.add_argument('--bpb-docs', type=int, default=64)
    ap.add_argument('--max-seconds', type=float, default=1e9)
    ap.add_argument('--tasks', default=DEFAULT); ap.add_argument('--fewshot', default='mmlu:5,leaderboard_mmlu_pro:5')
    ap.add_argument('--budget', type=int, default=65536, help='padded tokens per forward')
    ap.add_argument('--limit', type=int, default=0, help='debug only: first N docs per leaf task')
    ap.add_argument('--docs-out', default='', help='also write one JSON line per document (task, doc, metrics) for clean-subset scoring')
    ap.add_argument('--kind', default='saga', choices=['saga', 'canto3b'], help='canto3b: Canto 3.3B through hf_port (torch path: '
                    'its widths are not powers of two, so the fused Triton paths are off), cl100k tokenizer, end-of-text 100257')
    ap.add_argument('--tokenizer', default='', help='tokenizer.json (default: Saga bpe65536_r1; canto3b: hf_port.cl100k_tokenizer_file())')
    a = ap.parse_args(); t_start = time.time()
    from tokenizers import Tokenizer
    from lm_eval.tasks import TaskManager, get_task_dict
    if a.kind == 'canto3b':
        sys.path.insert(0, R + '/runs17/chat'); import hf_port
        tok = Tokenizer.from_file(a.tokenizer or hf_port.cl100k_tokenizer_file()); EOT = 100257
    else:
        tok = Tokenizer.from_file(a.tokenizer or R + '/tok17/bpe65536_r1.json'); EOT = tok.token_to_id('<|eot|>')
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids

    def split(ctx, cont):                                   # lm-eval HFLM._encode_pair
        n = len(ctx) - len(ctx.rstrip())
        if n:
            ctx, cont = ctx[:-n], ctx[-n:] + cont
        whole, c = enc(ctx + cont), enc(ctx)
        return c, whole[len(c):]

    # ---- requests ----
    tm = TaskManager(include_path=R + '/evals17/tasks'); shots = dict(x.split(':') for x in a.fewshot.split(',') if x)
    groups = {}                                             # top-level name -> {leaf name: (task, by_doc)}
    pairs = {}
    skipped = []
    for name in a.tasks.split(','):
        try:
            lv = leaves(get_task_dict([name], tm), {})
        except Exception as e:                              # dataset not in the offline cache: skip it, say so
            print(f'FASTMC SKIP {name}: {type(e).__name__}: {str(e)[:160]}', flush=True); skipped.append(name); continue
        groups[name] = {}
        for ln, task in lv.items():
            if name in shots:
                task.set_config(key='num_fewshot', value=int(shots[name]))
            task.set_fewshot_seed(seed=1234)
            task.build_all_requests(limit=a.limit or None, rank=0, world_size=1)
            assert all(i.request_type == 'loglikelihood' for i in task.instances), f'{ln}: not loglikelihood'
            by_doc = collections.defaultdict(list)
            for inst in task.instances:
                by_doc[inst.doc_id].append(inst); pairs.setdefault(tuple(inst.arguments), None)
            groups[name][ln] = (task, by_doc)
    keys = list(pairs)
    # lm-eval HFLM._encode_pair for every pair, batched over all cores; cached on disk per (tokenizer, task set, few-shot, limit):
    # every model scored with the same tokenizer and tasks reuses it (2026-11-22: four Saga candidates tokenized the same 170M
    # tokens at once). The cache is used only if the ordered list of pairs is identical (sha1 of all pairs).
    import hashlib, pickle
    tokf = a.tokenizer or (hf_port.cl100k_tokenizer_file() if a.kind == 'canto3b' else R + '/tok17/bpe65536_r1.json')
    ph = hashlib.sha1()
    for ctx, cont in keys: ph.update(ctx.encode()); ph.update(b'\x00'); ph.update(cont.encode()); ph.update(b'\x01')
    ckey = hashlib.sha1(f'{tokf}|{os.path.getsize(tokf)}|{ph.hexdigest()}'.encode()).hexdigest()[:20]
    cdir = os.environ.get('FASTMC_CACHE', '/opt/fastmc_cache'); os.makedirs(cdir, exist_ok=True); cp = f'{cdir}/{a.kind}_{ckey}.pkl'
    tp = {}; byctx = collections.defaultdict(list)
    if os.path.exists(cp):
        t0c = time.time(); flat, off, nc = pickle.load(open(cp, 'rb'))
        for j in range(len(keys)):
            c = flat[off[j]:off[j] + nc[j]].tolist(); x = flat[off[j] + nc[j]:off[j + 1]].tolist()
            tp[j] = (c, x); byctx[flat[off[j]:off[j] + nc[j]].tobytes()].append(j)
        print(f'FASTMC tokenization cache hit {cp} ({time.time() - t0c:.0f} s)', flush=True)
    else:
        sp = []
        for ctx, cont in keys:
            n = len(ctx) - len(ctx.rstrip())
            sp.append((ctx[:-n], ctx[-n:] + cont) if n else (ctx, cont))
        uctx = list(dict.fromkeys(c for c, _ in sp))
        cenc = dict(zip(uctx, (e.ids for e in tok.encode_batch(uctx, add_special_tokens=False))))
        wenc = [e.ids for e in tok.encode_batch([c + x for c, x in sp], add_special_tokens=False)]
        for j, ((ctx, cont), whole) in enumerate(zip(sp, wenc)):
            c = cenc[ctx]; x = whole[len(c):]
            if not c:
                c = [EOT]
            assert x, (ctx[:80], cont[:80])
            tp[j] = (c, x); byctx[ctx].append(j)                 # same context string -> same ids (no tuple of ids per pair)
        nc = np.array([len(tp[j][0]) for j in range(len(keys))], dtype=np.int64)
        lens = nc + np.array([len(tp[j][1]) for j in range(len(keys))], dtype=np.int64)
        off = np.zeros(len(keys) + 1, dtype=np.int64); off[1:] = np.cumsum(lens)
        flat = np.fromiter((t for j in range(len(keys)) for part in tp[j] for t in part), dtype=np.uint32, count=int(off[-1]))
        tmpf = f'{cp}.{os.getpid()}.tmp'; pickle.dump((flat, off, nc), open(tmpf, 'wb'), protocol=4); os.replace(tmpf, cp)
        print(f'FASTMC tokenization cached to {cp}', flush=True)
    for j in range(0, len(keys), max(1, len(keys) // 3000)):    # batched encoding == HFLM._encode_pair, item by item
        c, x = split(*keys[j]); assert (c or [EOT]) == tp[j][0] and x == tp[j][1], ('encode mismatch', keys[j][0][-80:], keys[j][1])
    # sequences: (ids, [(pair j, start of the continuation in ids)]), single-token options share their context
    seqs = []
    for _key, js in byctx.items():
        c = tp[js[0]][0]                                   # the context ids (same for every pair under this key)
        one = [j for j in js if len(tp[j][1]) == 1]
        if one:
            ids = list(c)[-SEQ:]
            seqs.append((ids, [(j, None) for j in one]))       # None: read the last position
        for j in js:
            if len(tp[j][1]) > 1:
                ids = (list(c) + tp[j][1])[-SEQ:]; st = len(ids) - len(tp[j][1]); assert st >= 1
                seqs.append((ids, [(j, st)]))
    naive = sum(min(SEQ, len(tp[j][0]) + len(tp[j][1])) for j in range(len(keys)))
    ntok = sum(len(s[0]) for s in seqs)
    print(f'FASTMC {len(keys)} pairs -> {len(seqs)} sequences, {ntok:,} tokens (per-pair {naive:,}, {naive / ntok:.2f}x less); '
          f'requests built in {time.time() - t_start:.0f} s', flush=True)

    # ---- model ----
    if a.kind == 'canto3b':
        t0 = time.time(); model = hf_port.build('canto3b', a.ckpt); M = sys.modules[type(model).__module__]
        cfg = model.config; W = model.head.weight
        print(f'FASTMC canto3b loaded in {time.time() - t0:.0f} s (hf_port torch path)', flush=True)

        def hidden(ids, am):                                # EpodeForCausalLM.forward, non-fused branch, no cache, no head
            B, T = ids.shape
            pos = (am.long().cumsum(-1) - 1).clamp(min=0)
            mg, ml = model._masks(am, B, T, 0, ids.device)
            inv = M._rope(cfg, cfg.rope_theta, ids.device); inv_g = M._rope(cfg, cfg.rope_theta_global or cfg.rope_theta, ids.device)
            x = model.emb(ids).float() * (cfg.emb_scale or cfg.d ** .5); v1 = None
            for b in model.blocks:
                x, v1 = b(x, pos, inv_g if b.is_global else inv, mg if b.is_global else ml, v1, None)
            return model.norm(x)
    else:
        import importlib.util                                 # force the latest fused engine for lm_eval17's import
        sp = importlib.util.spec_from_file_location('modeling_epode', os.path.join(os.environ.get('FASTMC_ENGINE', '/opt/ev/fused'), 'modeling_epode.py'))
        me = importlib.util.module_from_spec(sp); sys.modules['modeling_epode'] = me; sp.loader.exec_module(me)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lr_common as LC
        t0 = time.time(); model = LC.build_x24q() if a.ckpt == LC.X24Q else LC.build_any(a.ckpt)
        M = sys.modules[type(model).__module__]
        assert M.FUSED_PREFILL and M.FUSED_ATTN, 'fused prefill path is off (EPODE_FUSED_PREFILL / EPODE_FUSED_ATTN)'
        cfg = model.config; W = model.head.weight
        print(f'FASTMC model loaded in {time.time() - t0:.0f} s from {M.__file__}', flush=True)

        def hidden(ids, am):                                # EpodeForCausalLM.forward, fused branch, no cache, no head
            B, T = ids.shape
            pos = (am.long().cumsum(-1) - 1).clamp(min=0)
            mg = ml = M._FlashMask(am, T)
            inv = M._rope(cfg, cfg.rope_theta, ids.device); inv_g = M._rope(cfg, cfg.rope_theta_global or cfg.rope_theta, ids.device)
            x = model.emb(ids).float() * (cfg.d ** .5)
            model._fp8_prepare()
            xf = x.reshape(B * T, cfg.d); h16 = torch.empty(B * T, cfg.d, device=x.device, dtype=W.dtype); v1 = None
            M._k_rms[(B * T,)](xf, xf, model.blocks[0].n1.weight, xf, xf, h16, M._EPS, D=cfg.d, HAS_A=False, OUT32=False, OUT16=True)
            for i, b in enumerate(model.blocks):
                nw = model.blocks[i + 1].n1.weight if i + 1 < len(model.blocks) else model.norm.weight
                xf, v1, h16 = b.forward_handoff(xf, h16, nw, pos, inv_g if b.is_global else inv, mg if b.is_global else ml, v1, None, (B, T, cfg.d))
            return h16.view(B, T, cfg.d)

    def score_variant(var, spec):
        """the original scoring + metrics of fast_mc.py on the current (edited) model; returns its result dict."""
        ll = np.zeros(len(keys)); greedy = np.zeros(len(keys), dtype=bool)
        order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i][0]))
        batches, cur = [], []
        for i in order:                                         # longest first: padded size = B x first length
            if cur and (len(cur) + 1) * len(seqs[cur[0]][0]) > a.budget:
                batches.append(cur); cur = []
            cur.append(i)
        batches.append(cur)
        t1 = time.time(); done = 0
        with torch.inference_mode():
            for bi, bt in enumerate(batches):
                T = len(seqs[bt[0]][0]); B = len(bt)
                arr = np.full((B, T), EOT, dtype=np.int64); am = np.zeros((B, T), dtype=np.int64)
                pos, tgt, own = [], [], []
                for b, i in enumerate(bt):
                    ids, items = seqs[i]; arr[b, :len(ids)] = ids; am[b, :len(ids)] = 1
                    for j, st in items:
                        if st is None:
                            pos.append([b * T + len(ids) - 1]); tgt.append([tp[j][1][0]])
                        else:
                            pos.append(list(range(b * T + st - 1, b * T + len(ids) - 1))); tgt.append(ids[st:])
                        own.append([j] * len(tgt[-1]))
                h = hidden(torch.from_numpy(arr).cuda(), torch.from_numpy(am).cuda()).reshape(B * T, cfg.d)
                P = torch.tensor([p for q in pos for p in q], device='cuda'); Tg = torch.tensor([t for q in tgt for t in q], device='cuda')
                O = np.array([o for q in own for o in q])
                lp = torch.empty(len(P), device='cuda', dtype=torch.float64); ok = torch.empty(len(P), device='cuda', dtype=torch.bool)
                for q in range(0, len(P), 8192):
                    z = M.lin(h[P[q:q + 8192]].to(W.dtype), W).float()
                    z = cfg.softcap * torch.tanh(z / cfg.softcap)
                    t = Tg[q:q + 8192]
                    lp[q:q + 8192] = -F.cross_entropy(z, t, reduction='none').double(); ok[q:q + 8192] = z.argmax(-1) == t
                lp = lp.cpu().numpy(); ok = ok.cpu().numpy()
                np.add.at(ll, O, lp)
                bad = np.zeros(len(keys), dtype=bool); np.logical_or.at(bad, O, ~ok)
                js = np.unique(O); greedy[js] = ~bad[js]
                done += sum(len(seqs[i][0]) for i in bt)
                if bi % 50 == 0:
                    print(f'FASTMC batch {bi}/{len(batches)} B={B} T={T} {done / (time.time() - t1):,.0f} tok/s', flush=True)
        dt = time.time() - t1
        print(f'FASTMC scored {ntok:,} tokens in {dt:.1f} s = {ntok / dt:,.0f} tokens/s ({len(batches)} batches)', flush=True)
        LL = {k: (float(ll[j]), bool(greedy[j])) for j, k in enumerate(keys)}

        # ---- metrics: lm-eval process_results; groups (mmlu) = mean over all their documents (lm-eval weight_by_size) ----
        out = {'name': var['name'], 'spec': var.get('spec', {}), 'ckpt': a.ckpt, 'pairs': len(keys), 'sequences': len(seqs), 'tokens': ntok, 'tokens_per_pair_way': naive,
               'score_seconds': round(dt, 1), 'limit': a.limit, 'skipped': skipped}
        docs_f = open(a.docs_out, 'w') if a.docs_out else None
        for name, lv in groups.items():
            tot = collections.defaultdict(float); n_all = 0; per = {}
            for ln, (task, by_doc) in lv.items():
                sums = collections.defaultdict(float); n = 0
                for d, insts in sorted(by_doc.items()):
                    insts = sorted(insts, key=lambda i: i.idx)
                    res = task.process_results(insts[0].doc, [LL[tuple(i.arguments)] for i in insts])
                    for k, v in res.items():
                        if isinstance(v, (int, float, bool, np.floating)):
                            sums[k] += float(v)
                    if docs_f is not None:
                        docs_f.write(json.dumps({'task': ln, 'doc_id': d, 'doc': {k: v for k, v in insts[0].doc.items() if isinstance(v, (str, int, float, list))},
                                                 'metrics': {k: float(v) for k, v in res.items() if isinstance(v, (int, float, bool, np.floating))}}, default=str) + '\n')
                    n += 1
                per[ln] = {k: round(100 * v / n, 2) for k, v in sums.items()} | {'n': n}
                for k, v in sums.items():
                    tot[k] += v
                n_all += n
            r = {k: round(100 * v / n_all, 2) for k, v in tot.items()}; r['n'] = n_all
            if len(lv) > 1:
                r['subtasks'] = per
            out[name] = r
            print('FASTMC', name, json.dumps({k: v for k, v in r.items() if k != 'subtasks'}), flush=True)
        if all(t in out for t in A8):
            pick = lambda t: out[t].get('acc_norm', out[t]['acc']) if t not in ('winogrande', 'boolq') else out[t]['acc']
            out['avg8'] = round(sum(pick(t) for t in A8) / 8, 2)
        out['seconds'] = round(time.time() - t_start)
        if docs_f is not None: docs_f.close()
        return out

    import lr_merge
    variants = json.load(open(a.variants))
    done_names = set()
    if os.path.exists(a.out):
        done_names = {json.loads(l)['name'] for l in open(a.out) if l.strip()}
    bpb_data = LC.text_bytes(a.bpb_docs, LC.DOMAINS)

    def bpb_eval():
        res = {}
        with torch.inference_mode():
            for d, rows in bpb_data.items():
                nll = 0.; nb = 0
                for ids, nbytes in rows:
                    x = torch.tensor([ids], device='cuda')
                    lg = model(input_ids=x).logits[0].float()
                    nll += float(F.cross_entropy(lg[:-1], x[0, 1:], reduction='sum')); nb += nbytes
                res[d] = round(nll / math.log(2) / nb, 5)
        return res
    for var in variants:
        if var['name'] in done_names:
            continue
        if time.time() - t_start > a.max_seconds:
            print('FASTMC_MULTI stop: time budget', flush=True); break
        tv = time.time()
        spec = lr_merge.materialize(model, var.get('spec', {}))
        undo = LC.apply_variant(model, spec)
        try:
            out = score_variant(var, spec)
            out['bpb'] = bpb_eval(); out['bpb_mean7'] = round(float(np.mean([out['bpb'][d] for d in LC.DOMAINS if d != 'chat_plain'])), 5)
            out['params_total'], out['params_active'] = LC.param_count(model, spec)
            out['n_blocks'] = len(model.blocks); out['variant_seconds'] = round(time.time() - tv)
        finally:
            undo()
        out.pop('spec_obj', None)
        with open(a.out, 'a') as fo:
            fo.write(json.dumps(out, default=str) + '\n')
        print('FASTMC_MULTI', json.dumps({k: out.get(k) for k in ('name', 'avg8', 'bpb_mean7', 'params_total', 'variant_seconds')} | {'mmlu': out['mmlu']['acc']}), flush=True)
    print('FASTMC_MULTI_DONE', round(time.time() - t_start), 's', flush=True)



if __name__ == '__main__':
    main()
