"""Download of public synthetic pretraining sources for the 5B high-quality mix (2026-11-26)
5b数据"). Only the parts needed to select 5B tokens after filtering, into /opt/saga_loop/dl/synth/<repo>:
  nvidia/Nemotron-Pretraining-Specialized-v1.2: Multiple-Choice (all, 7.3 GB), Generative (all, 0.7 GB), Fact-Seeking (first 8 of 72
      shards, ~5 GB)   (licence cc-by-4.0 / cc-by-2.0 per sample)
  HuggingFaceFW/finephrase: first 10 shards each of faq, tutorial, table, math (~11 GB)   (odc-by)
  opencsg/chinese-cosmopedia: first 12 of 58 shards (~14 GB)   (apache-2.0)
Resumable; prints DL_SYNTH_DONE with the bytes per repo."""
import os
from huggingface_hub import HfApi, snapshot_download
B = '/opt/saga_loop/dl/synth'; api = HfApi()
plan = {
    'nvidia/Nemotron-Pretraining-Specialized-v1.2': lambda fs: [f for f in fs if f.startswith(('Nemotron-Pretraining-Multiple-Choice/', 'Nemotron-Pretraining-Generative/'))]
        + sorted(f for f in fs if f.startswith('Nemotron-Pretraining-Fact-Seeking/'))[:8],
    'HuggingFaceFW/finephrase': lambda fs: sum((sorted(f for f in fs if f.startswith(c + '/') and f.endswith('.parquet'))[:10]
                                               for c in ('faq', 'tutorial', 'table', 'math')), []),
    'opencsg/chinese-cosmopedia': lambda fs: sorted(f for f in fs if f.startswith('data/') and f.endswith('.parquet'))[:12],
}
for repo, pick in plan.items():
    fs = api.list_repo_files(repo, repo_type='dataset'); want = pick(fs) + [f for f in fs if f.lower().startswith(('readme', 'license'))]
    d = f"{B}/{repo.replace('/', '__')}"; os.makedirs(d, exist_ok=True)
    for t in range(5):
        try:
            snapshot_download(repo, repo_type='dataset', local_dir=d, allow_patterns=want, max_workers=16); break
        except Exception as e: print('retry', repo, t, str(e)[:120], flush=True)
    n = sum(os.path.getsize(os.path.join(r, x)) for r, _, xs in os.walk(d) for x in xs)
    print('DL_SYNTH', repo, len(want), 'files', round(n / 1e9, 1), 'GB', flush=True)
print('DL_SYNTH_DONE', flush=True)
