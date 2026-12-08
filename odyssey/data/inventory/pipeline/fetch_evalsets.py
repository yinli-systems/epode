#!/usr/bin/env python3
"""fetch_evalsets.py - fetch benchmark test/validation items that /opt/evals17/decon* does not have yet, for the 13-gram index only.

Writes /opt/pretrain_next/data500b/decon/extra/<name>.txt, one item per line (all string fields of a row joined; lists flattened).
These files are used ONLY to build the decontamination index; nothing here is ever training data.
A dataset that is missing / gated / renamed is logged and skipped (see decon/extra/FETCH_LOG.json); nothing is guessed silently.
usage: HF_HOME=/opt/hf_home fetch_evalsets.py [--out /opt/pretrain_next/data500b/decon/extra]
"""
import argparse, json, os, sys, traceback

# (name, repo, config or None, splits)
SETS = [
    ('arabicmmlu', 'MBZUAI/ArabicMMLU', 'All', ['test', 'dev']),
    ('belebele_arb', 'facebook/belebele', 'arb_Arab', ['test']),
    ('belebele_zho', 'facebook/belebele', 'zho_Hans', ['test']),
    ('belebele_eng', 'facebook/belebele', 'eng_Latn', ['test']),
    ('alghafa_native', 'OALL/AlGhafa-Arabic-LLM-Benchmark-Native', '*', ['test', 'validation']),
    ('acva', 'OALL/ACVA', '*', ['test', 'validation']),
    ('aratrust', 'asas-ai/AraTrust', None, ['test']),
    ('arabic_exams', 'OALL/Arabic_EXAMS', None, ['test', 'validation']),
    ('math500', 'HuggingFaceH4/MATH-500', None, ['test']),
    ('omni_math', 'KbsdJames/Omni-MATH', None, ['test']),
    ('olympiadbench', 'Hothan/OlympiadBench', 'OE_TO_maths_en_COMP', ['train']),
    ('aime_aimo', 'AI-MO/aimo-validation-aime', None, ['train']),
    ('amc_aimo', 'AI-MO/aimo-validation-amc', None, ['train']),
    ('aime2024', 'Maxwell-Jia/AIME_2024', None, ['train']),
    ('theoremqa', 'TIGER-Lab/TheoremQA', None, ['test']),
    ('minif2f', 'cat-searcher/minif2f-lean4', None, ['test', 'validation']),
    ('swebench_verified', 'princeton-nlp/SWE-bench_Verified', None, ['test']),
    ('swebench_lite', 'princeton-nlp/SWE-bench_Lite', None, ['test', 'dev']),
    ('followbench', 'YuxinJiang/FollowBench', None, ['train']),
    ('multi_if', 'facebook/Multi-IF', None, ['train']),
    ('mtbench', 'HuggingFaceH4/mt_bench_prompts', None, ['train']),
    ('longbench_v2', 'THUDM/LongBench-v2', None, ['train']),
    ('bbh', 'lukaemon/bbh', '*', ['test']),
    ('musr', 'TAUR-Lab/MuSR', None, ['murder_mysteries', 'object_placements', 'team_allocation']),
    ('zebralogic', 'allenai/ZebraLogicBench', 'grid_mode', ['test']),
    ('gsm_plus', 'qintongli/GSM-Plus', None, ['test']),
    ('cfbench', 'ictnlp/CFBench', None, ['train', 'test']),
    ('cluewsc', 'clue/clue', 'cluewsc2020', ['test', 'validation']),
    ('c3', 'clue/clue', 'c3', ['test', 'validation']),
    ('gaokao_bench', 'hails/agieval-gaokao-mathqa', None, ['test']),
]


def flatten(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values(): yield from flatten(x)
    elif isinstance(v, (list, tuple)):
        for x in v: yield from flatten(x)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/opt/pretrain_next/data500b/decon/extra')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from datasets import load_dataset
    log = {}
    for name, repo, cfg, splits in SETS:
        if os.path.exists(f'{a.out}/{name}.txt'):
            log[name] = 'exists'; continue
        n = 0; errs = []
        with open(f'{a.out}/{name}.txt.tmp', 'w') as f:
            from datasets import get_dataset_config_names
            cfgs = get_dataset_config_names(repo) if cfg == '*' else [cfg]
            for c, sp in [(c, sp) for c in cfgs for sp in splits]:
                try:
                    ds = load_dataset(repo, c, split=sp, cache_dir=os.environ.get('HF_DATASETS_CACHE'))
                except Exception as e:
                    errs.append(f'{sp}: {type(e).__name__}: {str(e)[:160]}'); continue
                try:
                    drop = [c for c, ft in ds.features.items() if type(ft).__name__ in ('Image', 'Audio', 'Video')]
                    if drop:
                        ds = ds.remove_columns(drop)
                    for row in ds:
                        t = ' '.join(s for s in flatten(row) if len(s) < 200000).replace('\n', ' ')
                        if len(t) >= 40:
                            f.write(t + '\n'); n += 1
                except Exception as e:
                    errs.append(f'{sp} rows: {type(e).__name__}: {str(e)[:160]}')
        if n:
            os.replace(f'{a.out}/{name}.txt.tmp', f'{a.out}/{name}.txt')
        else:
            os.remove(f'{a.out}/{name}.txt.tmp')
        log[name] = dict(repo=repo, config=cfg, items=n, errors=errs)
        print(name, n, errs[:1], flush=True)
    json.dump(log, open(f'{a.out}/FETCH_LOG.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
