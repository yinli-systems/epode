"""Download approved external data into /opt/saga_loop/dl/<name>, budget-limited per repo.
Each item: (name, repo_id, repo_type, include-regex, byte budget). Files are picked in repo order until the budget is reached."""
import os, re, sys, json, time
os.environ['HF_HUB_OFFLINE'] = '0'; os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
from huggingface_hub import HfApi, hf_hub_download
api = HfApi(); D = '/opt/saga_loop/dl'; GB = 1 << 30
LANGS = ['jpn_Jpan', 'kor_Hang', 'spa_Latn', 'fra_Latn', 'deu_Latn', 'rus_Cyrl', 'por_Latn', 'arb_Arab', 'vie_Latn', 'ind_Latn', 'ita_Latn', 'tur_Latn', 'tha_Thai', 'hin_Deva']
ITEMS = [('bge-m3', 'BAAI/bge-m3', 'model', r'^(?!onnx/).*', 4 * GB),
         ('aya', 'CohereForAI/aya_dataset', 'dataset', r'.*', 2 * GB),
         ('wiki_zh', 'wikimedia/wikipedia', 'dataset', r'^20231101\.zh/', 6 * GB),
         ('wiki_en', 'wikimedia/wikipedia', 'dataset', r'^20231101\.en/', 22 * GB),
         ('zh_fineweb_edu', 'opencsg/chinese-fineweb-edu-v2', 'dataset', r'.*\.(parquet|jsonl|json\.gz|jsonl\.gz)$', 10 * GB)] + \
        [(f'fw2_{l}', 'HuggingFaceFW/fineweb-2', 'dataset', rf'^data/{l}/train/', int(1.5 * GB)) for l in LANGS] + \
        [('pg19', 'emozilla/pg19', 'dataset', r'.*\.parquet$', 12 * GB),
         ('qwen3_30b_thinking_fp8', 'Qwen/Qwen3-30B-A3B-Thinking-2507-FP8', 'model', r'.*', 40 * GB)]
only = sys.argv[1:]
for name, repo, rt, inc, budget in ITEMS:
    if only and name not in only: continue
    out = f'{D}/{name}'; os.makedirs(out, exist_ok=True)
    if os.path.exists(f'{out}/.done'): print('SKIP_DONE', name, flush=True); continue
    try:
        files = [f for f in api.list_repo_tree(repo, repo_type=rt, recursive=True) if hasattr(f, 'size') and f.size is not None and re.search(inc, f.path)]
    except Exception as e:
        print('LIST_FAIL', name, repr(e)[:200], flush=True); continue
    if rt == 'model': files.sort(key=lambda f: f.path)
    pick, tot = [], 0
    for f in files:
        if tot + f.size > budget and pick: break
        pick.append(f); tot += f.size
    print('PLAN', name, repo, len(pick), 'files', round(tot / GB, 2), 'GB', flush=True)
    t0 = time.time(); ok = 0
    for f in pick:
        for attempt in range(3):
            try: hf_hub_download(repo, f.path, repo_type=rt, local_dir=out); ok += 1; break
            except Exception as e: print('RETRY', name, f.path, repr(e)[:120], flush=True); time.sleep(10)
    open(f'{out}/.done', 'w').write(json.dumps(dict(repo=repo, files=ok, gb=round(tot / GB, 2))))
    print('DONE', name, ok, '/', len(pick), 'files', round(tot / GB, 2), 'GB', round(time.time() - t0), 's', flush=True)
print('DL_ALL_DONE', flush=True)
