#!/usr/bin/env python3
"""Fetch the v15 high-quality additions (commonsense QA, verified math, verified code, verified SWE trajectories)
anonymously from the Hugging Face Hub: table files only, capped per repository.

Selection rule: human-written or produced by open-weight models, answers verified where the card says so, licenses
that allow training (no NC, no closed-model teachers, no Llama-naming obligations); gated repositories are skipped.
usage: fetch_hq15.py --out /opt/data14/raw15 [--batch b]
Batch b (2026-11-08): the model is non-commercial, so NC and closed-model-generated sets are included; repositories
that ship a loading script are read from the Hub's refs/convert/parquet branch.
"""
import argparse, json, os, time

# repo, file-name substrings to keep (empty = all tables), cap in GB
SPECS = [
    ('tau/commonsense_qa', [], 1), ('allenai/social_i_qa', [], 1), ('allenai/cosmos_qa', [], 1), ('allenai/qasc', [], 1),
    ('allenai/quartz', [], 1), ('ChilleD/StrategyQA', [], 1),
    ('open-r1/OpenR1-Math-220k', ['default/'], 6), ('zwhe99/DeepMath-103K', [], 6),
    ('nvidia/OpenMathReasoning', ['cot-0000', 'cot-0001', 'cot-0002', 'cot-0003'], 12),
    ('bigcode/self-oss-instruct-sc2-exec-filter-50k', [], 2), ('deepmind/code_contests', ['train-'], 12), ('BAAI/TACO', [], 6),
    ('nvidia/OpenCodeReasoning', ['split_0'], 12),
    ('togethercomputer/CoderForge-Preview', ['filtered_reward1'], 25), ('nvidia/Nemotron-SFT-SWE-v2', [], 25),
]
SPECS_B = [
    ('allenai/social_i_qa', [], 1), ('allenai/cosmos_qa', [], 1), ('allenai/art', [], 1), ('Salesforce/cos_e', ['v1.11'], 1),
    ('open-r1/OpenR1-Math-220k', ['default'], 6), ('MegaScience/MegaScience', [], 8), ('facebook/natural_reasoning', [], 6),
    ('KodCode/KodCode-V1', ['train'], 6), ('TIGER-Lab/WebInstruct-verified', ['train-'], 4), ('nvidia/OpenMathInstruct-2', ['train_1M'], 6),
    ('SWE-bench/SWE-smith-trajectories', [], 4), ('nebius/SWE-agent-trajectories', [], 6),
]
# batch c: more commonsense (knowledge bases, stories, procedures, temporal and causal sets); several ids are tried
SPECS_C = [
    ('allenai/swag', ['regular'], 1), ('jaredfern/codah', [], 1), ('community-datasets/generics_kb', ['generics_kb_best'], 2),
    ('allenai/atomic', [], 2), ('openworld-domains/conceptnet-full-en-essentials', [], 4), ('mintujupally/ROCStories', [], 1),
    ('allenai/common_gen', [], 1), ('12ml/e-CARE', [], 1), ('CogComp/mc_taco', [], 1), ('ajibawa-2023/WikiHow', [], 3),
    ('INK-USC/riddle_sense', [], 1), ('INK-USC/numer_sense', [], 1), ('allenai/wiqa', [], 1), ('allenai/ropes', [], 1),
    ('tasksource/commonsense_qa_2.0', [], 1), ('allenai/sciq', [], 1),
]
TABLE = ('.parquet', '.jsonl', '.jsonl.gz', '.json', '.arrow', '.csv', '.tsv', '.txt.gz')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--batch', default='a'); a = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=False); inv = {}
    for repo, keep, cap in ({'a': SPECS, 'b': SPECS_B, 'c': SPECS_C}[a.batch]):
        rev = None
        try:
            info = api.dataset_info(repo, files_metadata=True, token=False)
            if not any(s.rfilename.endswith(TABLE) for s in info.siblings):      # script-based repo: use the converted parquet branch
                rev = 'refs/convert/parquet'
                info = api.dataset_info(repo, revision=rev, files_metadata=True, token=False)
        except Exception as e:
            print('MISSING', repo, type(e).__name__, str(e)[:120], flush=True); inv[repo] = dict(error=str(e)[:200]); continue
        if getattr(info, 'gated', False):
            print('GATED_SKIP', repo, flush=True); inv[repo] = dict(gated=True); continue
        files = [(s.rfilename, s.size or 0) for s in info.siblings if s.rfilename.endswith(TABLE) and 'dataset_info' not in s.rfilename
                 and (not keep or any(k in s.rfilename for k in keep))]
        files.sort(); got, used = [], 0
        for fn, sz in files:
            if used + sz > cap * 2**30:
                break
            for attempt in range(4):
                try:
                    got.append(hf_hub_download(repo, fn, repo_type='dataset', revision=rev, token=False, local_dir=f'{a.out}/{repo.replace("/", "__")}'))
                    used += sz; break
                except Exception as e:
                    print('RETRY', repo, fn, type(e).__name__, str(e)[:80], flush=True); time.sleep(5 * (attempt + 1))
        inv[repo] = dict(files=len(got), of=len(files), gb=round(used / 2**30, 2), revision=rev, license=(info.card_data or {}).get('license') if info.card_data else None)
        print('GOT', repo, json.dumps(inv[repo]), flush=True)
        json.dump(inv, open(f'{a.out}/inventory_{a.batch}.json', 'w'), indent=1)
    print('FETCH15_DONE', flush=True)


if __name__ == '__main__':
    main()
