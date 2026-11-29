#!/usr/bin/env python3
"""epic15a19: summary table for the code-regression experiments: valsuite (suite_v1) metrics and old-heldout val for
px_base, pxbase_seed18, px_C, pxC_seed18, pxCk3, pxC_code28 (+ C top-k inference), plus code4k cluster means.
usage: summarize_px4.py > results/code_regression_summary.json"""
import json, gzip, os, collections
W = '/opt/pretrain_next/epic15a19_20261129'; V = f'{W}/results/valsuite'
runs = ['px_base', 'pxbase_seed18', 'px_C', 'pxC_seed18', 'pxCk3', 'pxC_code28', 'pxC_topk3', 'pxC_topk4']
keys = ['vs_bpb_all', 'vs_bpb_en', 'vs_bpb_zh', 'vs_bpb_code', 'vs_bpb_code_py', 'vs_bpb_code_doc', 'vs_bpb_math', 'vs_bpb_long',
        'vs_code_pair_acc', 'vs_code_body_bpb', 'vs_code_nextline_em', 'vs_math_pair_step_acc', 'vs_math_pair_ans_acc', 'vs_math_mc_acc',
        'vs_fact_pair_acc', 'vs_cloze_acc', 'vs_eot_auc']
out = {'valsuite': {}, 'old_heldout_val_end': {}, 'code4k': {}}
for r in runs:
    f = f'{V}/{r}.summary.json'
    if os.path.exists(f):
        m = json.load(open(f)); out['valsuite'][r] = {k: m.get(k) for k in keys}
    lj = f'{W}/runs/{r}/log.jsonl'
    if os.path.exists(lj):
        val = [json.loads(l) for l in open(lj) if '"event": "val"' in l]
        if val: out['old_heldout_val_end'][r] = dict(step=val[-1]['step'], mean=val[-1]['mean'], **val[-1]['bpb'])
items = [json.loads(l) for l in open(f'{W}/valsuite_code4k/probes/code_pairs.jsonl')]
cl = collections.defaultdict(list)
for i, it in enumerate(items): cl[(it['template'], it['bad'])].append(i)
for r in runs:
    f = f'{V}/c4k_{r}.items.json.gz'
    if not os.path.exists(f): continue
    a = json.load(gzip.open(f))['vs_code_pair_acc']
    cm = [sum(a[i] for i in idx) / len(idx) for idx in cl.values()]
    out['code4k'][r] = dict(item_acc=round(sum(a) / len(a), 4), cluster_mean=round(sum(cm) / len(cm), 4),
                            clamp_all_reverse_words_running_max={f'{t}#{j}': round(sum(a[i] for i in idx) / len(idx), 3)
                                for j, ((t, b), idx) in enumerate(cl.items()) if t in ('clamp_all', 'reverse_words', 'running_max')})
print(json.dumps(out, indent=1))
