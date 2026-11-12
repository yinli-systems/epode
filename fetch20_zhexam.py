"""(v20 sources) Fetch Chinese exam / CLUE sources (raw files only) and the evaluation datasets of the new scoreboard columns."""
import os, json, time
from huggingface_hub import snapshot_download
tok = None
try: tok = open('/root/.kf_hf_token').read().strip() or None
except Exception: pass
SETS = [('coig', 'BAAI/COIG', None), ('cmexam', 'fzkuji/CMExam', None), ('cmb', 'FreedomIntelligence/CMB', None),
        ('clue', 'clue/clue', ['chid/*', 'cluewsc2020/*', 'c3/*', 'ocnli/*', 'cmnli/*', 'afqmc/*', 'tnews/*', 'iflytek/*', 'csl/*']),
        ('m3ke', 'TJUNLP/M3KE', None), ('xiezhi', 'Yuxiang-Huang/xiezhi', None), ('fincorpus', 'Duxiaoman-DI/FinCorpus', ['*exam*']),
        ('gaokao', 'RUCAIBox/gaokao-bench', None), ('logiqa_zh', 'jiacheng-ye/logiqa-zh', None), ('exam_zh', 'Mxode/Chinese-Exam-QA', None)]
rep = {}
for name, repo, pats in SETS:
    t0 = time.time()
    try:
        p = snapshot_download(repo, repo_type='dataset', local_dir=f'/opt/data20/raw/{name}', allow_patterns=pats, token=tok, max_workers=4)
        sz = sum(os.path.getsize(os.path.join(d, x)) for d, _, f in os.walk(p) for x in f if '/.cache/' not in d)
        rep[name] = dict(repo=repo, ok=True, mb=round(sz / 2**20, 1), s=round(time.time() - t0))
    except Exception as e:
        rep[name] = dict(repo=repo, ok=False, error=type(e).__name__)
    print('DL22', name, json.dumps(rep[name]), flush=True)
# evaluation datasets (cached for the milestone suite)
import datasets
for repo, cfgs in (('haonan-li/cmmlu', None), ('hails/agieval-aqua-rat', [None]), ('hails/agieval-logiqa-en', [None]), ('hails/agieval-lsat-ar', [None]), ('hails/agieval-sat-math', [None]),
                   ('hails/agieval-gaokao-chinese', [None]), ('hails/agieval-logiqa-zh', [None]), ('hails/agieval-jec-qa-kd', [None])):
    try:
        names = cfgs or datasets.get_dataset_config_names(repo)
        for n in names[:80]: datasets.load_dataset(repo, n)
        print('EVALDS', repo, len(names), 'ok', flush=True)
    except Exception as e: print('EVALDS', repo, 'failed', type(e).__name__, str(e)[:100], flush=True)
print('DL22_DONE', flush=True)
