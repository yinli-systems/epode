#!/usr/bin/env python3
"""Download pinned public high-quality corpora with per-source byte budgets. Writes one manifest of exact files and revisions."""
import json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
from huggingface_hub import HfApi, hf_hub_download

PLAN = [  # name, repo, revision, path prefix, budget GB, license
    ('swallow_code', 'tokyotech-llm/swallow-code-v2', 'a98c80e3cc', 'stage5-auto-format/python/', 50, 'apache-2.0'),
    ('swallow_math_qa', 'tokyotech-llm/swallow-math-v2', 'b59a686bca', 'stage3-ablations/qa/', 30, 'apache-2.0'),
    ('swallow_math_text', 'tokyotech-llm/swallow-math-v2', 'b59a686bca', 'stage3-ablations/textbook/', 25, 'apache-2.0'),
    ('finepdfs_edu', 'HuggingFaceFW/finepdfs-edu', '9cfabe2127', 'data/eng_Latn/', 40, 'odc-by'),
    ('edu_zh', 'opencsg/Fineweb-Edu-Chinese-V2.1', 'a5b574efa4', '4_5/', 40, 'apache-2.0'),
    ('opc_anneal', 'OpenCoder-LLM/opc-annealing-corpus', '078e4bc1d3', '', 27, 'odc-by'),
]


def main(root):
    api = HfApi(); manifest = []
    for name, repo, rev, prefix, budget, lic in PLAN:
        info = api.dataset_info(repo, revision=rev, files_metadata=True)
        files = [s for s in info.siblings if s.rfilename.startswith(prefix) and s.rfilename.endswith(('.parquet', '.jsonl', '.jsonl.gz', '.json.gz', '.jsonl.zst'))]
        random.Random(name).shuffle(files)
        picked, total = [], 0
        for s in files:
            if total + (s.size or 0) > budget * 1e9:
                continue
            picked.append(s); total += s.size or 0
        print('PLAN', name, len(picked), 'of', len(files), round(total / 1e9, 1), 'GB', flush=True)
        dest = f'{root}/{name}'
        with ThreadPoolExecutor(6) as pool:
            for p in pool.map(lambda s: hf_hub_download(repo, s.rfilename, repo_type='dataset', revision=info.sha, local_dir=dest), picked):
                pass
        manifest.append(dict(name=name, repo=repo, revision=info.sha, license=lic, files=[s.rfilename for s in picked], bytes=total))
        json.dump(manifest, open(f'{root}/MANIFEST.json', 'w'), indent=1)
        print('DONE', name, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
