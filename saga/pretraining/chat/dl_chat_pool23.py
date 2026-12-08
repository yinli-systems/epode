#!/usr/bin/env python3
"""Public chat / preference / reasoning data for the next Saga Chat round (2026-11-23), downloaded while the GPU of pod M
trains the format ablation. Licences checked on the HF cards: tulu-3-sft-mixture and tulu-3 preference mixture ODC-BY,
oasst2 Apache-2.0, ultrafeedback_binarized MIT, smoltalk Apache-2.0 (card text), Skywork-Reward-Preference-80K (card),
OpenMathReasoning / OpenCodeReasoning CC-BY-4.0 (subsets: 12 of 144 cot shards, 6 of 30 split_0 shards). The model is
non-commercial; model-generated data is allowed by the project policy (still verified and decontaminated later).
usage: dl_chat_pool23.py OUT_DIR"""
import sys
from huggingface_hub import snapshot_download
out = sys.argv[1]
J = [('allenai/tulu-3-sft-mixture', ['data/*.parquet']),
     ('HuggingFaceTB/smoltalk', ['data/all/*.parquet']),
     ('OpenAssistant/oasst2', ['*.jsonl.gz', 'data/*.parquet']),
     ('allenai/llama-3.1-tulu-3-8b-preference-mixture', ['data/*.parquet']),
     ('HuggingFaceH4/ultrafeedback_binarized', ['data/train_prefs*.parquet', 'data/test_prefs*.parquet']),
     ('Skywork/Skywork-Reward-Preference-80K-v0.2', ['data/*.parquet', '*.parquet']),
     ('nvidia/OpenMathReasoning', [f'data/cot-{i:05d}-of-00144.parquet' for i in range(12)]),
     ('nvidia/OpenCodeReasoning', [f'split_0/train-{i:05d}-of-00030.parquet' for i in range(6)])]
for repo, pats in J:
    p = snapshot_download(repo, repo_type='dataset', local_dir=f'{out}/{repo.replace("/", "__")}', allow_patterns=pats + ['README.md'], max_workers=8)
    print('DL_DONE', repo, p, flush=True)
print('DL_ALL_DONE', flush=True)
