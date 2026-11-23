#!/usr/bin/env python3
"""Prompt pool for Saga on-policy DPO (2026-11-22). Every prompt carries a machine-checkable ground truth (ifg_check.py).
  rlvr   allenai/RLVR-IFeval (14,973 single-constraint prompts, Tulu 3), mapped to lm-eval ids by rlvr_ifeval.to_spec
  multi  allenai/IF_multi_constraints_upto5 (95,373 prompts, 1-5 constraints, IFEval + IFTrain ids; IFBench paper's RLVR data).
         Dropped sources: aya (non en/zh languages), wildjailbreak / wildguard (safety prompts). Dropped: response_language not
         en/zh, prompts > 6,000 chars. Stratified by number of constraints (more weight on 2-5: IFEval has multi-constraint prompts).
decon: decon_chat.py check runs on 'messages' = the task text with the constraint sentences removed (see build).
ctl:  the checker must reproduce lm-eval's per-prompt strict verdict on an IFEval samples file (must be 100%).
usage: dpo_pool.py build OUT.jsonl [--multi 24000] | dpo_pool.py ctl SAMPLES_IFEVAL.jsonl"""
import ast, collections, json, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = '/opt/saga_chat/data/raw'


def build(out, n_multi):
    import pandas as pd
    import rlvr_ifeval as RV
    rows = []; drop = collections.Counter()
    x = pd.read_parquet(f'{R}/RLVR-IFeval/train.parquet')
    for i, r in x.iterrows():
        msgs = ast.literal_eval(r['messages']) if isinstance(r['messages'], str) else list(r['messages'])
        g = json.loads(r['ground_truth']); sid, kw = RV.to_spec(g, r['constraint'])
        if not sid: drop['rlvr_unmapped'] += 1; continue
        rows.append({'id': f'rlvr-{i:05d}', 'src': 'rlvr', 'user': msgs[0]['content'], 'cons_text': [r['constraint']],
                     'gt': [{'instruction_id': [sid], 'kwargs': [kw]}]})
    nr = len(rows)
    x = pd.read_parquet(f'{R}/IF_multi_constraints_upto5/train.parquet')
    by_n = collections.defaultdict(list)
    for i, r in x.iterrows():
        k = r['key']
        if any(s in k for s in ('aya', 'wildjailbreak', 'wildguard')): drop['multi_src'] += 1; continue
        msgs = ast.literal_eval(r['messages']) if isinstance(r['messages'], str) else list(r['messages'])
        u = msgs[0]['content']
        if len(u) > 6000: drop['multi_long'] += 1; continue
        g = ast.literal_eval(r['ground_truth'])
        g0 = g[0]; kws = [k2 or {} for k2 in g0['kwargs']]
        if any(iid == 'language:response_language' and kw.get('language') not in ('en', 'zh') for iid, kw in zip(g0['instruction_id'], kws)):
            drop['multi_lang'] += 1; continue
        by_n[len(g0['instruction_id'])].append({'id': f'multi-{i:05d}', 'src': 'multi', 'user': u, 'gt': g,
                                                 'cons_text': [c for c in str(r['constraint']).split('\t') if c.strip()]})
    w = {1: 0.10, 2: 0.25, 3: 0.27, 4: 0.25, 5: 0.13}; rng = random.Random(23)
    for n, lst in by_n.items():
        rng.shuffle(lst); rows += lst[:int(w[n] * n_multi)]
    rng.shuffle(rows)
    with open(out, 'w') as f:
        for r in rows:
            # decontamination view: the task text without the appended constraint sentences (those are IFEval's own templates,
            # shared by design with every IFEval-style training set; matching them is not prompt contamination)
            t = r['user']
            for c in r['cons_text']:
                t = t.replace(c, ' ')
            r['messages'] = [{'role': 'user', 'content': t}]
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('DPO_POOL', len(rows), 'rlvr', nr, 'multi', len(rows) - nr, 'by_n', {n: min(len(l), int(w[n] * n_multi)) for n, l in by_n.items()}, 'dropped', dict(drop))


def ctl(path):
    import ifg_check
    rows = [json.loads(l) for l in open(path)]; agree = 0; dis = []
    for r in rows:
        d = r['doc']; resp = r['resps'][0][0] if isinstance(r['resps'][0], list) else r['resps'][0]
        got = ifg_check.check(resp, [{'instruction_id': d['instruction_id_list'], 'kwargs': d['kwargs']}], d['prompt'])
        ok = all(got) == bool(r['prompt_level_strict_acc']); agree += ok
        if not ok: dis.append((d['key'], got, r['inst_level_strict_acc']))
    print('DPO_POOL_CTL', f'{agree}/{len(rows)}', 'disagree', dis[:5])


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build(sys.argv[2], int(sys.argv[sys.argv.index('--multi') + 1]) if '--multi' in sys.argv else 24000)
    else:
        ctl(sys.argv[2])
