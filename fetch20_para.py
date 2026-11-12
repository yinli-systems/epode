"""(v20 sources) Fetch human-translated English-Chinese parallel text and answerable / unanswerable reading-comprehension data (raw files only)."""
import os, json, time
from huggingface_hub import snapshot_download, list_repo_files
tok = None
try: tok = open('/root/.kf_hf_token').read().strip() or None
except Exception: pass
SETS = [('news_commentary', 'Helsinki-NLP/news_commentary', ['*en-zh*', '*zh-en*']), ('iwslt2017', 'IWSLT/iwslt2017', ['*en-zh*', '*zh-en*', '*.py']),
        ('opus100', 'Helsinki-NLP/opus-100', ['en-zh/*']), ('wmt19', 'wmt/wmt19', ['zh-en/*']), ('unpc', 'Helsinki-NLP/un_pc', ['en-zh/*']),
        ('ted2020', 'Helsinki-NLP/ted2020', None), ('squad_v2', 'rajpurkar/squad_v2', None), ('truthfulqa', 'truthfulqa/truthful_qa', None)]
for name, repo, pats in SETS:
    t0 = time.time()
    try:
        files = list_repo_files(repo, repo_type='dataset', token=tok)
        if name == 'ted2020': pats = [f for f in files if 'en-zh' in f or 'zh_cn' in f or 'zh-cn' in f][:40] or ['README.md']
        p = snapshot_download(repo, repo_type='dataset', local_dir=f'/opt/data20/raw/{name}', allow_patterns=pats, token=tok, max_workers=4)
        got = [(os.path.relpath(os.path.join(d, x), p), os.path.getsize(os.path.join(d, x)) >> 20) for d, _, f in os.walk(p) for x in f if '/.cache/' not in d]
        print('DL23', name, 'ok', round(time.time() - t0), 's', sorted(got, key=lambda g: -g[1])[:6], '| repo files:', len(files), flush=True)
    except Exception as e:
        print('DL23', name, 'failed', type(e).__name__, str(e)[:120].replace(tok or '\0', '***'), flush=True)
print('DL23_DONE', flush=True)
