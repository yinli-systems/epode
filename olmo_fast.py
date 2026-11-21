#!/usr/bin/env python3
"""Fast lm-eval / OLMo-protocol multiple-choice scoring for Saga checkpoints (2026-11-21).

Requests come from lm-eval itself (TaskManager, build_all_requests, process_results), so splits, prompts, few-shot
contexts and lm-eval's metrics (acc, acc_norm, TruthfulQA mc2, ...) are lm-eval's. Only the log-likelihoods are computed
differently: every unique (context, continuation) pair is tokenized like lm-eval's HFLM (trailing spaces of the context
move to the continuation, no BOS with our tokenizer), packed first-fit into 4096-token rows and scored by the training
model in one pass, with document-masked attention whose boundaries (cu_seqlens) are the pair boundaries. So each pair
sees only itself, as in a batch-1 run, but a 7B MoE scores tens of thousands of tokens per forward.

Extra OLMo-protocol metrics, as in runs17/v8/unc_score.py (which produced the radar numbers of va9_t):
  acc_uncond     argmax log P(c | ctx) - log P(c | "Answer:")   (ARC-Easy, ARC-Challenge, OpenBookQA)
  acc_per_token  argmax log P(c | ctx) / continuation tokens     (HellaSwag, PIQA)
Positive control: acc / acc_norm of the same pass must reproduce the model's own lm-eval rows (fulleval7b.py).

usage: olmo_fast.py --ckpt X.f16.pt --out res.json [--tasks a,b,...] [--micro 16] [--fewshot task:n,...]
env:   KF_ATTN=flex on GPUs without FA4 (sitecustomize.py), PYTHONPATH = repo, kfv3, ace (as eval_kf12.py)
"""
import argparse, collections, json, sys, time
import numpy as np, torch
import torch.nn.functional as F

R = '/opt/keyframe-v12-20261106'
UNC = {'arc_easy', 'arc_challenge', 'openbookqa'}
PTOK = {'hellaswag', 'piqa'}
DEFAULT = 'arc_easy,arc_challenge,openbookqa,hellaswag,piqa,winogrande,boolq,sciq,copa,truthfulqa_mc2'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--cfg', default=R + '/kf7b65_cfg.json'); ap.add_argument('--tokenizer', default=R + '/tok17/bpe65536_r1.json')
    ap.add_argument('--tasks', default=DEFAULT); ap.add_argument('--micro', type=int, default=16)
    ap.add_argument('--fewshot', default='', help='task:n,... few-shot counts (lm-eval sampler, seed 1234)')
    ap.add_argument('--bos', type=int, default=0, help='1 = prepend <|eot|> to every pair (lm-eval adds none with our tokenizer)')
    a = ap.parse_args()
    t_start = time.time()
    import eval_kf12 as E, kf12_model as KF, keyframe_extreme_backend as backend
    import keyframe_train_take5_v4 as K
    from lm_eval.tasks import TaskManager, get_task_dict
    backend.configure_performance(True); backend.enable_fa4()
    tok = KF.load_tokenizer(a.tokenizer)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    SEQ = E.SEQ

    def split(ctx, cont):                         # lm-eval HFLM._encode_pair
        n = len(ctx) - len(ctx.rstrip())
        if n:
            ctx, cont = ctx[:-n], ctx[-n:] + cont
        whole, c = enc(ctx + cont), enc(ctx)
        return c, whole[len(c):]

    # ---- requests from lm-eval ----
    tm = TaskManager(); shots = dict(x.split(':') for x in a.fewshot.split(',') if x)
    tasks, pairs = {}, {}
    for name in a.tasks.split(','):
        task = get_task_dict([name], tm)[name]
        if name in shots:
            task.set_config(key='num_fewshot', value=int(shots[name])); task.set_fewshot_seed(seed=1234)
        task.build_all_requests(limit=None, rank=0, world_size=1)
        assert all(i.request_type == 'loglikelihood' for i in task.instances), f'{name}: not a loglikelihood task'
        by_doc = collections.defaultdict(list)
        for inst in task.instances:
            by_doc[inst.doc_id].append(inst)
            pairs.setdefault(tuple(inst.arguments), None)
            if name in UNC:
                pairs.setdefault(('Answer:', inst.arguments[1]), None)
        tasks[name] = (task, by_doc)
    keys = list(pairs)
    segs = []
    for ctx, cont in keys:
        c, x = split(ctx, cont)
        if not c or a.bos:
            c = [K.EOT] + c                        # lm-eval: empty context -> the end-of-text token
        ids = (c + x)[-SEQ:]; st = len(ids) - len(x)
        assert st >= 1 and x, (ctx[:80], cont[:80])
        segs.append((ids, st))
    ntoks = sum(len(s[0]) for s in segs)
    print(f'OLMOFAST {len(keys)} unique pairs, {ntoks} tokens, {len(tasks)} tasks; requests built in {time.time() - t_start:.0f} s', flush=True)

    # ---- pack: first-fit decreasing into SEQ-token rows ----
    order = sorted(range(len(segs)), key=lambda i: -len(segs[i][0]))
    rows, fill, place = [], [], {}
    for i in order:
        n = len(segs[i][0])
        for r in range(max(0, len(rows) - 64), len(rows)):
            if fill[r] + n <= SEQ:
                place[i] = (r, fill[r]); rows[r].append(i); fill[r] += n
                break
        else:
            place[i] = (len(rows), 0); rows.append([i]); fill.append(n)
    print(f'OLMOFAST packed into {len(rows)} rows, fill {ntoks / (len(rows) * SEQ):.1%}', flush=True)

    # ---- score ----
    model, c = E.load(a.ckpt, a.cfg)
    shadow = K.Shadow(model)
    ll = np.zeros(len(segs)); wrong = np.zeros(len(segs))
    t0 = time.time()
    with shadow.on(), torch.inference_mode():
        w = model.head.weight.bfloat16()
        for s in range(0, len(rows), a.micro):
            batch = rows[s:s + a.micro]; B = a.micro
            arr = np.full((B, SEQ), K.EOT, dtype=np.int64); bounds = []
            for b, r in enumerate(batch):
                offs = []
                for i in r:
                    o = place[i][1]; arr[b, o:o + len(segs[i][0])] = segs[i][0]; offs.append(o)
                bounds += [b * SEQ + o for o in sorted(offs)]
                if fill[s + b] < SEQ:
                    bounds.append(b * SEQ + fill[s + b])          # padding = its own document
            for b in range(len(batch), B):
                bounds.append(b * SEQ)                            # empty rows: one padding document each
            bounds.append(B * SEQ)
            cu = torch.tensor(bounds, dtype=torch.int32, device='cuda')
            mx = int(np.diff(bounds).max())
            masks = (backend.VarlenMask(cu, mx, c.window), backend.VarlenMask(cu, mx, 0))
            x = torch.from_numpy(arr).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                h = model.hidden(x, masks)
            pos, tgt, own = [], [], []
            for b, r in enumerate(batch):
                for i in r:
                    ids, st = segs[i]; o = place[i][1]
                    p = np.arange(o + st - 1, o + len(ids) - 1) + b * SEQ
                    pos.append(p); tgt.append(np.asarray(ids[st:])); own.append(np.full(len(p), i))
            pos, tgt, own = (torch.from_numpy(np.concatenate(v)).cuda() for v in (pos, tgt, own))
            flat = h.reshape(-1, h.shape[-1])
            acc = torch.zeros(len(segs), device='cuda', dtype=torch.float64)
            bad = torch.zeros(len(segs), device='cuda', dtype=torch.float64)
            for q in range(0, len(pos), 16384):
                lg = F.linear(flat[pos[q:q + 16384]].bfloat16(), w).float()
                lg = c.softcap * torch.tanh(lg / c.softcap)
                t = tgt[q:q + 16384]
                acc.index_add_(0, own[q:q + 16384], -F.cross_entropy(lg, t, reduction='none').double())
                bad.index_add_(0, own[q:q + 16384], (lg.argmax(-1) != t).double())
            ll += acc.cpu().numpy(); wrong += bad.cpu().numpy()
    dt = time.time() - t0
    print(f'OLMOFAST scored {ntoks} tokens in {dt:.1f} s = {ntoks / dt:,.0f} tokens/s (incl. padding {len(rows) * SEQ / dt:,.0f})', flush=True)
    LL = {k: (float(ll[j]), bool(wrong[j] == 0), len(segs[j][0]) - segs[j][1]) for j, k in enumerate(keys)}

    # ---- metrics ----
    out = {'ckpt': a.ckpt, 'pairs': len(keys), 'tokens': ntoks, 'rows': len(rows), 'score_seconds': round(dt, 1)}
    for name, (task, by_doc) in tasks.items():
        docs = {inst.doc_id: inst.doc for insts in by_doc.values() for inst in insts}
        sums = collections.defaultdict(float); n = 0; extra = collections.Counter()
        for d, insts in sorted(by_doc.items()):
            insts = sorted(insts, key=lambda i: i.idx)
            res = [LL[tuple(i.arguments)][:2] for i in insts]
            for k, v in task.process_results(docs[d], res).items():
                if isinstance(v, (int, float, bool, np.floating)):
                    sums[k] += float(v)
            n += 1
            if name in UNC | PTOK:
                gold = task.doc_to_target(docs[d]); ch = task.doc_to_choice(docs[d])
                g = ch.index(gold) if isinstance(gold, str) else int(gold)
                cond = [LL[tuple(i.arguments)][0] for i in insts]; nt = [max(1, LL[tuple(i.arguments)][2]) for i in insts]
                extra['acc_per_token'] += max(range(len(cond)), key=lambda k: cond[k] / nt[k]) == g
                if name in UNC:
                    unc = [LL[('Answer:', i.arguments[1])][0] for i in insts]
                    extra['acc_uncond'] += max(range(len(cond)), key=lambda k: cond[k] - unc[k]) == g
        r = {k: round(100 * v / n, 2) for k, v in sums.items()}
        r.update({k: round(100 * v / n, 2) for k, v in extra.items()}); r['n'] = n
        out[name] = r
        print('OLMOFAST', name, json.dumps(r), flush=True)
    out['seconds'] = round(time.time() - t_start)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('OLMOFAST_DONE', json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}), flush=True)


if __name__ == '__main__':
    main()
