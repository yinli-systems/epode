#!/usr/bin/env python3
"""v17 base-model benchmarks for Epode checkpoints, on top of eval_kf12.py (same model loading, packing and scoring).

  mmlu_pro / mmlu_pro_cf   MMLU-Pro (10 options), letter and cloze formats, stratified subsample per category
  gpqa / gpqa_cf           GPQA Diamond (198), letter and cloze formats
  *_abpb                   answer bits per byte of the gold option in the cloze format: a low-noise signal for small
                           models where accuracy sits near chance (Signal and Noise, 2025)
  bbh                      BIG-Bench Hard, official 3-shot chain-of-thought, greedy, exact match on "So the answer is"
  math500                  eval_kf12's MATH-500 4-shot greedy (boxed answer)
usage: eval17.py --ckpt C --cfg CFG --tokenizer TOK --out OUT.json [--tasks mc17,bbh,math500] [--mmlu-pro 2000] [--bbh 40]
"""
import argparse, collections, json, math, random, re, sys, time
import numpy as np
import eval_kf12 as E
import keyframe_train_take5_v4 as K

EV17 = '/opt/evals17/evalset17.json'
BBH = '/opt/evals17/bbh17.json'


def eval_mc17(model, c, enc, n_pro):
    items = json.load(open(EV17))
    rng = random.Random(17)
    pro = [it for it in items if it['task'] == 'mmlu_pro']
    keep_q = set()
    by_cat = collections.defaultdict(list)
    for i, it in enumerate(pro):
        by_cat[it['cat']].append(i)
    per = max(1, n_pro // max(1, len(by_cat)))
    for cat, idx in by_cat.items():
        keep_q.update(rng.sample(idx, min(per, len(idx))))
    # letter and cloze items alternate per question in the file: keep both formats of the sampled questions
    sel, qi = [], -1
    for it in items:
        if it['task'] == 'mmlu_pro':
            qi += 1
        if it['task'].startswith('mmlu_pro') and qi not in keep_q:
            continue
        sel.append(it)
    segs, index = [], []
    for ii, it in enumerate(sel):
        for ci, (ctx, cont) in enumerate(it['choices']):
            a, b = enc(ctx), enc(cont)
            a = a[-(2000 - len(b)):]
            segs.append(((ii, ci), [K.EOT] + a + b, 1 + len(a))); index.append((ii, ci, max(1, len(cont))))
    lp = E.logprobs(model, c, segs)
    sc = collections.defaultdict(dict)
    for (ii, ci, chars), v in zip(index, lp):
        sc[ii][ci] = (float(v), chars)
    res, _ = K.score_items(sel, sc)
    res = {k: round(v, 2) for k, v in res.items() if k in ('mmlu_pro', 'mmlu_pro_cf', 'gpqa', 'gpqa_cf')}
    for t in ('mmlu_pro_cf', 'gpqa_cf'):                      # answer bits per byte of the gold option
        vals = [(-sc[ii][it['gold']][0] / math.log(2)) / max(1, len(it['choices'][it['gold']][1].encode()))
                for ii, it in enumerate(sel) if it['task'] == t]
        res[t.replace('_cf', '_abpb')] = round(float(np.mean(vals)), 4)
    res['mmlu_pro_n'] = len(keep_q)
    return res


def eval_bbh(model, c, enc, decode, per_task):
    d = json.load(open(BBH))
    prompts, golds, tasks = [], [], []
    for t, v in sorted(d.items()):
        pre = enc(v['prefix'])
        for it in v['items'][:per_task]:
            prompts.append([K.EOT] + pre + enc(it['q'])); golds.append(it['gold']); tasks.append(t)
    outs = E.generate(model, c, enc, prompts, 256, '\n\nQ:', decode)
    by = collections.defaultdict(list)
    for o, g, t in zip(outs, golds, tasks):
        m = re.search(r'answer is\s*(.+?)\s*(?:\.\s*$|\.\s*\n|$)', o.strip(), re.S)
        a = (m.group(1) if m else o.strip().split('\n')[-1]).strip().strip('.').strip()
        by[t].append(a.lower() == g.lower())
    per = {t: 100 * sum(v) / len(v) for t, v in by.items()}
    return round(float(np.mean(list(per.values()))), 2), {t: round(v, 1) for t, v in per.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--cfg', required=True)
    ap.add_argument('--tokenizer', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--tasks', default='mc17,bbh,math500'); ap.add_argument('--mmlu-pro', type=int, default=2000)
    ap.add_argument('--bbh', type=int, default=40); ap.add_argument('--math', type=int, default=500)
    a = ap.parse_args()
    import keyframe_extreme_backend as backend
    from tokenizers import Tokenizer
    backend.configure_performance(True); backend.enable_fa4()
    tok = Tokenizer.from_file(a.tokenizer)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    decode = lambda ids: tok.decode([i for i in ids if i != K.EOT])
    model, c = E.load(a.ckpt, a.cfg)
    res, t0 = dict(ckpt=a.ckpt), time.time()
    tasks = a.tasks.split(',')
    if 'mc17' in tasks:
        res.update(eval_mc17(model, c, enc, a.mmlu_pro)); print('PART mc17', json.dumps(res), flush=True)
    if 'bbh' in tasks:
        res['bbh'], res['bbh_tasks'] = eval_bbh(model, c, enc, decode, a.bbh); print('PART bbh', res['bbh'], flush=True)
    if 'math500' in tasks:
        res['math500'] = E.eval_math(model, c, enc, decode, a.math); print('PART math500', res['math500'], flush=True)
    res['seconds'] = round(time.time() - t0)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('EVAL17', json.dumps({k: v for k, v in res.items() if k != 'bbh_tasks'}), flush=True)


if __name__ == '__main__':
    main()
