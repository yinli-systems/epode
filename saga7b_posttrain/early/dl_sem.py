"""Semantic-understanding datasets (approved 'all downloads'). Small; each into /opt/saga_loop/dl/sem/<name>."""
import os, sys, json
os.environ['HF_HUB_OFFLINE'] = '0'
from huggingface_hub import HfApi, snapshot_download
api = HfApi(); D = '/opt/saga_loop/dl/sem'
REPOS = ['allenai/winogrande', 'facebook/anli', 'aps/super_glue', 'clue/clue', 'ehovy/race', 'C-MTEB/LCQMC', 'C-MTEB/OCNLI', 'C-MTEB/AFQMC',
         'maveriq/bigbenchhard', 'lukaemon/bbh', 'nightingal3/fig-qa', 'tasksource/implicatures', 'ErnestSDavis/winograd_wsc', 'pkavumba/balanced-copa',
         'tasksource/babi_nli', 'Rowan/hellaswag', 'allenai/ropes', 'tasksource/bigbench', 'CLUEbenchmark/CLUE', 'tasksource/ruletaker', 'jhu-cogsci/hans',
         'tasksource/crowdsource_ambiguity', 'metaeval/linguisticprobing', 'tasksource/sarcasm_news_headline', 'tasksource/ambient', 'dim/ruozhiba', 'LooksJuicy/ruozhiba']
for r in REPOS:
    name = r.replace('/', '__'); out = f'{D}/{name}'
    if os.path.exists(f'{out}/.done'): print('SKIP', r, flush=True); continue
    try:
        info = api.dataset_info(r, files_metadata=True)
        files = [s for s in info.siblings if s.size is not None]
        tot = sum(s.size for s in files)
        pats = None
        if tot > 3 << 30:  # big repos: parquet only, cap by picking files under budget
            if r == 'tasksource/bigbench': pats = ['*parquet*'] if any('parquet' in s.rfilename for s in files) else ['*']
            sel = [s for s in files if (s.rfilename.endswith(('.parquet', '.json', '.jsonl')))]
            sel.sort(key=lambda s: s.size); acc, keep = 0, []
            for s in sel:
                if acc + s.size > 3 << 30: break
                acc += s.size; keep.append(s.rfilename)
            pats = keep
        snapshot_download(r, repo_type='dataset', local_dir=out, allow_patterns=pats, max_workers=8)
        os.makedirs(out, exist_ok=True); open(f'{out}/.done', 'w').write(json.dumps(dict(gb=round(tot / (1 << 30), 3))))
        print('DONE', r, round(tot / (1 << 30), 3), 'GB', flush=True)
    except Exception as e:
        print('FAIL', r, type(e).__name__, str(e)[:120], flush=True)
print('DLSEM_DONE', flush=True)
