"""decon39 supplement: GPQA (local CSVs from frontier18_data; HF copy is gated), CMMLU (raw zip, its HF loader needs custom
code), BBH (per-task configs), ARC-AGI-2 (its split names); MBPP train/validation/prompt removed from the index (MBPP+ items
are indexed as mbppplus; the other MBPP train problems are legitimate training data)."""
import os, sys, json, csv, glob, zipfile, io, collections
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1')
sys.path.insert(0, '/opt/t18/weak')
from decon39 import ld, S, W
it = json.load(open(f'{W}/items39.json')); n0 = len(it)
it = [x for x in it if x[0] not in ('mbpp_train', 'mbpp_validation', 'mbpp_prompt')]; c = collections.Counter(removed_mbpp_non_test=n0 - len(it))
def add(s, q, full=''):
    q = S(q).strip()
    if q: it.append((s, q, (q + '\n' + S(full)).strip())); c[s] += 1
for f in glob.glob('/workspace/kf_eval28/frontier18_data/evals17/gpqa/gpqa_*.csv'):
    for r in csv.DictReader(open(f, encoding='utf-8', errors='replace')):
        add('gpqa', r.get('Question'), ' '.join(r.get(k, '') for k in ('Correct Answer', 'Incorrect Answer 1', 'Incorrect Answer 2', 'Incorrect Answer 3')))
from huggingface_hub import hf_hub_download, list_repo_files
try:
    fs = list_repo_files('haonan-li/cmmlu', repo_type='dataset'); z = [f for f in fs if f.endswith('.zip')]
    for zf in z:
        p = hf_hub_download('haonan-li/cmmlu', zf, repo_type='dataset')
        with zipfile.ZipFile(p) as Z:
            for n in Z.namelist():
                if n.endswith('.csv') and '/test/' in n:
                    for r in csv.DictReader(io.TextIOWrapper(Z.open(n), encoding='utf-8')): add('cmmlu', r.get('Question'), ' '.join(r.get(k, '') for k in 'ABCD'))
except Exception as e: print('CMMLU_FAIL', repr(e)[:200], flush=True)
import datasets
for cfg in datasets.get_dataset_config_names('SaylorTwift/bbh'):
    for r in ld('SaylorTwift/bbh', cfg, split='test'): add('bbh', r.get('input'), r.get('target'))
for sp in ('test', 'eval', 'evaluation', 'validation'):
    d = ld('arc-agi-community/arc-agi-2', split=sp)
    for r in d: add('arc_agi2', S(r)[:2000], '')
    if len(d): break
json.dump(it, open(f'{W}/items39.json', 'w'), ensure_ascii=False)
print('SUPP39', len(it), json.dumps(dict(c)), flush=True)
