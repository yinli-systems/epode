#!/usr/bin/env python3
"""Fast periodic evaluation for v12 checkpoints: minutes, not hours.

mc    same items and scoring as the older models (subsampled, seeded), so scores compare directly
bpb   bits per byte on held-out text per domain: comparable across tokenizers, unlike loss
gsm8k few-shot greedy generation, same prompts and extraction as before
mbpp  generated code really runs against its tests in the pt_exec sandbox
"""
import argparse, collections, glob, json, math, multiprocessing as mp, os, random, re, time
import numpy as np, torch
import torch.nn.functional as F
import keyframe_train_take5_v4 as K
import kf12_model as KF
import keyframe_extreme_backend as backend
import pt_exec

EVAL = '/opt/omni-tide-20261102/data/keyframe_evalset_v4.json'
GEN = '/opt/omni-tide-20261102/data/keyframe_genevalset_v2.json'
CODE = '/opt/omni-tide-20261102/data/codeset.json'
SEQ = 4096


def load(path, cfg):
    sd = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    c = K.Cfg()
    for k, v in json.load(open(cfg)).items():
        setattr(c, k, v)
    c.seq = SEQ
    if os.environ.get('KF_ARCH'):               # architecture candidates (arch17.py): same model class the trainer built
        import arch17
        model = arch17.build(c, os.environ['KF_ARCH'])
    else:
        model = KF.Model12(c)
    state = sd.get('model', sd)
    wrapped = any(k.startswith('emb.base.') for k in state)
    if not wrapped:
        r = model.load_state_dict(state, strict=False)
    model.emb = KF.ScaledEmbedding(model.emb, c.d ** .5)
    if wrapped:
        r = model.load_state_dict(state, strict=False)
    # strict=False only for the tied head and non-persistent buffers: anything else missing means the wrong model class
    # (a GDN checkpoint loaded into Model12 left random layers and scored BPB 2-4x too high, 2026-11-10)
    skip = lambda k: k in ('head.weight', 'emb.weight') or k.endswith('.load') or k.startswith('mtp_')
    bad_m, bad_u = [k for k in r.missing_keys if not skip(k)], [k for k in r.unexpected_keys if not skip(k)]
    if bad_m or bad_u:
        raise SystemExit(f'checkpoint does not match the model (KF_ARCH={os.environ.get("KF_ARCH", "")}): missing {bad_m[:4]} unexpected {bad_u[:4]}')
    model.head.weight = model.emb.base.weight
    return model.cuda().eval(), c


def pack(segs):
    """segs: (key, ids, start). First-fit into SEQ rows; returns rows and placements."""
    order = sorted(range(len(segs)), key=lambda i: -len(segs[i][1]))
    rows, fill, place = [], [], {}
    for i in order:
        n = len(segs[i][1])
        for r in range(max(0, len(rows) - 32), len(rows)):
            if fill[r] + n <= SEQ:
                place[i] = (r, fill[r]); rows[r] += segs[i][1]; fill[r] += n
                break
        else:
            place[i] = (len(rows), 0); rows.append(list(segs[i][1])); fill.append(n)
    return rows, place


@torch.inference_mode()
def logprobs(model, c, segs, micro=8):
    """Sum of log p over each segment's tokens from `start` on."""
    rows, place = pack(segs)
    by_row = collections.defaultdict(list)
    for i, (r, o) in place.items():
        by_row[r].append((i, o))
    out = np.zeros(len(segs))
    w = model.head.weight.bfloat16()
    for s in range(0, len(rows), micro):
        arr = np.full((micro, SEQ), K.EOT, dtype=np.int64)
        for b, r in enumerate(rows[s:s + micro]):
            arr[b, :len(r)] = r
        x = torch.from_numpy(arr).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = model.hidden(x, backend.masks_from_cpu(arr, c))
        pos, tgt, own = [], [], []
        for b in range(min(micro, len(rows) - s)):
            for i, o in by_row[s + b]:
                _, ids, st = segs[i]
                p = np.arange(o + st - 1, o + len(ids) - 1) + b * SEQ
                pos.append(p); tgt.append(np.asarray(ids[st:])); own.append(np.full(len(p), i))
        pos, tgt, own = (torch.from_numpy(np.concatenate(v)).cuda() for v in (pos, tgt, own))
        flat = h.reshape(-1, h.shape[-1])
        acc = torch.zeros(len(segs), device='cuda', dtype=torch.float64)
        for q in range(0, len(pos), 16384):
            lg = F.linear(flat[pos[q:q + 16384]].bfloat16(), w).float()
            lg = c.softcap * torch.tanh(lg / c.softcap)
            acc.index_add_(0, own[q:q + 16384], -F.cross_entropy(lg, tgt[q:q + 16384], reduction='none').double())
        out += acc.cpu().numpy()
    return out


def eval_mc(model, c, enc, per_task):
    items = json.load(open(EVAL))
    rng = random.Random(7)
    by = collections.defaultdict(list)
    for it in items:
        by[it['task']].append(it)
    chosen = [it for t, v in sorted(by.items()) for it in rng.sample(v, min(per_task, len(v)))]
    segs, index = [], []
    for ii, it in enumerate(chosen):
        for ci, (ctx, cont) in enumerate(it['choices']):
            a, b = enc(ctx), enc(cont)
            a = a[-(1000 - len(b)):]
            segs.append(((ii, ci), [K.EOT] + a + b, 1 + len(a))); index.append((ii, ci, max(1, len(cont))))
    lp = logprobs(model, c, segs)
    sc = collections.defaultdict(dict)
    for (ii, ci, chars), v in zip(index, lp):
        sc[ii][ci] = (float(v), chars)
    res, _ = K.score_items(chosen, sc)
    res = {k: round(v, 2) for k, v in res.items()}
    res.update(K.avg8(res))
    return res


def eval_bpb(model, c, enc, heldout, docs):
    res = {}
    for f in sorted(glob.glob(heldout + '/*.jsonl')):
        texts = [json.loads(l)[:6000] for _, l in zip(range(docs), open(f))]
        segs = [(i, [K.EOT] + enc(t)[:SEQ - 2], 1) for i, t in enumerate(texts)]
        res[os.path.basename(f)[:-6]] = round(-logprobs(model, c, segs).sum() / math.log(2) / sum(len(t.encode()) for t in texts), 4)
    return res


@torch.inference_mode()
def generate_recompute(model, c, enc_ids, prompts, max_new, stop, decode, batch=32):
    """Fixed-shape greedy decode by recomputation: slow per token, trivial at this size, and shares the training forward."""
    out = []
    w = model.head.weight.bfloat16()
    for s in range(0, len(prompts), batch):
        rows = prompts[s:s + batch]
        L = -(-(max(map(len, rows)) + max_new) // 128) * 128
        x = torch.full((len(rows), L), K.EOT, dtype=torch.long, device='cuda')
        n = torch.tensor([len(r) for r in rows], device='cuda')
        for b, r in enumerate(rows):
            x[b, :len(r)] = torch.tensor(r, device='cuda')
        start, ar = n.clone(), torch.arange(len(rows), device='cuda')
        done = torch.zeros(len(rows), dtype=torch.bool, device='cuda')
        # one document per row: EOT only at position 0, so masks are static except padding, which is causally unseen
        for t in range(max_new):
            arr = x.cpu().numpy().copy(); arr[arr == K.EOT] = 3; arr[:, 0] = K.EOT
            with torch.autocast('cuda', dtype=torch.bfloat16):
                h = model.hidden(x, backend.masks_from_cpu(arr, c))
            nxt = F.linear(h[ar, n - 1].bfloat16(), w).argmax(-1)
            live = ~done
            x[ar[live], n[live]] = nxt[live]; n = torch.where(live, n + 1, n)
            done |= (nxt == K.EOT) | (n >= L)
            if t % 16 == 15:
                for b in range(len(rows)):
                    if not done[b] and stop in decode(x[b, start[b]:n[b]].tolist()):
                        done[b] = True
            if done.all():
                break
        for b in range(len(rows)):
            out.append(decode([v for v in x[b, start[b]:n[b]].tolist() if v != K.EOT]).split(stop)[0])
    return out


def generate(model, c, enc_ids, prompts, max_new, stop, decode):
    from kf12_infer import generate_kv
    return generate_kv(model, c, enc_ids, prompts, max_new, stop, decode)


def eval_gsm(model, c, enc, decode, n):
    t = json.load(open(GEN))['gsm8k']
    items = t['items'][:n]
    pre = enc(t['prefix'])
    outs = generate(model, c, enc, [[K.EOT] + pre + enc(i['q']) for i in items], min(t['max_new'], 256), t['stop'], decode)
    ok = sum(1 for o, i in zip(outs, items) if (lambda a, b: a is not None and b is not None and abs(a - b) < 1e-6 * max(1, abs(b)))(K._num(K.gsm_extract(o)), K._num(i['gold'])))
    return round(100 * ok / max(1, len(items)), 2)


def eval_math(model, c, enc, decode, n):
    t = json.load(open(GEN))['math500']
    items = t['items'][:n]
    pre = enc(t['prefix'])
    outs = generate(model, c, enc, [[K.EOT] + pre + enc(i['q']) for i in items], t['max_new'], t['stop'], decode)
    ok = sum(K.math_norm(K.last_boxed(o)) == K.math_norm(i['gold']) for o, i in zip(outs, items))
    return round(100 * ok / max(1, len(items)), 2)


HE_STRIP = False   # --he-strip: strip trailing whitespace from prompts, the protocol eval_hf14.py uses for public models


def eval_humaneval(model, c, enc, decode, n, strip=None):
    items = json.load(open(CODE))['humaneval'][:n]
    strip = HE_STRIP if strip is None else strip
    pr = [i['prompt'].rstrip() if strip else i['prompt'] for i in items]
    outs = generate(model, c, enc, [[K.EOT] + enc(p) for p in pr], 384, '\ndef ', decode)
    trim = lambda o: re.split(r'\n(?:if __name__|print\(|class |#)', o)[0]
    lines = [json.dumps(dict(uid=i['task_id'], code=p + trim(o), tests=[i['test'] + f"\ncheck({i['entry_point']})", 'assert True', 'assert True'])) for o, i, p in zip(outs, items, pr)]
    with mp.get_context('spawn').Pool(8) as pool:
        res = pool.map(pt_exec.run, lines)
    return round(100 * sum(s == 'pass' for _, s in res) / max(1, len(res)), 2)


def eval_mbpp(model, c, enc, decode, n):
    d = json.load(open(CODE))
    shots = ''.join(f"Question: {s['text']}\nAnswer:\n```python\n{s['code'].strip()}\n```\n\n" for s in d['mbpp_shots'])
    items = d['mbpp'][:n]
    prompts = [[K.EOT] + enc(shots + f"Question: {i['text']}\nTests:\n" + '\n'.join(i['test_list'][:1]) + '\nAnswer:\n```python\n') for i in items]
    outs = generate(model, c, enc, prompts, 256, '```', decode)
    lines = [json.dumps(dict(uid=str(i['task_id']), code=o, tests=i['test_list'] + ['assert True'] * 2)) for o, i in zip(outs, items)]
    with mp.get_context('spawn').Pool(8) as pool:
        res = pool.map(pt_exec.run, lines)
    return round(100 * sum(s == 'pass' for _, s in res) / max(1, len(res)), 2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--cfg', required=True); ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--heldout', default='/opt/keyframe-v12-20261106/tok/heldout'); ap.add_argument('--mc', type=int, default=400)
    ap.add_argument('--docs', type=int, default=300); ap.add_argument('--gsm', type=int, default=128); ap.add_argument('--mbpp', type=int, default=100); ap.add_argument('--math', type=int, default=100); ap.add_argument('--humaneval', type=int, default=164); ap.add_argument('--tasks', default='mc,bpb,gsm8k,mbpp')
    ap.add_argument('--he-strip', action='store_true')
    a = ap.parse_args()
    global HE_STRIP
    HE_STRIP = a.he_strip
    t0 = time.time()
    backend.configure_performance(True); backend.enable_fa4()
    tok = KF.load_tokenizer(a.tokenizer)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
    model, c = load(a.ckpt, a.cfg)
    shadow = K.Shadow(model)
    tasks = a.tasks.split(',')
    res = dict(ckpt=a.ckpt)
    with shadow.on():
        if 'mc' in tasks:
            res['mc'] = eval_mc(model, c, enc, a.mc)
        if 'bpb' in tasks:
            res['bpb'] = eval_bpb(model, c, enc, a.heldout, a.docs)
        # humaneval_raw / humaneval_rstrip: both prompt rules, since each one penalizes some tokenizers
        for name, fn, n in (('gsm8k', eval_gsm, a.gsm), ('math500', eval_math, a.math), ('humaneval', eval_humaneval, a.humaneval), ('mbpp', eval_mbpp, a.mbpp),
                            ('humaneval_raw', lambda *x: eval_humaneval(*x, strip=False), a.humaneval), ('humaneval_rstrip', lambda *x: eval_humaneval(*x, strip=True), a.humaneval)):
            if name in tasks:
                res[name] = fn(model, c, enc, decode, n)
    res['seconds'] = round(time.time() - t0)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('EVAL', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
