"""Knowledge anneal sources: Dolmino FLAN/StackExchange/math, Cosmopedia textbooks+wikihow+stories+web, Zhihu-KOL, COIG-CQIA, QA train splits."""
import os, random, fnmatch
os.environ['HF_HUB_OFFLINE'] = '0'
from huggingface_hub import HfApi, snapshot_download
api = HfApi(); D = '/opt/saga_loop/dl/k3'; R = random.Random(3)
def pick(repo, prefix, k):
    fs = sorted(f for f in api.list_repo_files(repo, repo_type='dataset') if f.startswith(prefix) and not f.endswith(('.md', '.gitattributes')))
    R.shuffle(fs); return fs[:k]
PLAN = [('allenai/dolmino-mix-1124', 'data/flan/', 12), ('allenai/dolmino-mix-1124', 'data/stackexchange/', 8), ('allenai/dolmino-mix-1124', 'data/math/', 200),
        ('HuggingFaceTB/cosmopedia', 'data/wikihow/', 2), ('HuggingFaceTB/cosmopedia', 'data/openstax/', 2), ('HuggingFaceTB/cosmopedia', 'data/khanacademy/', 1),
        ('HuggingFaceTB/cosmopedia', 'data/stanford/', 6), ('HuggingFaceTB/cosmopedia', 'data/stories/', 4), ('HuggingFaceTB/cosmopedia', 'data/web_samples_v2/', 4), ('HuggingFaceTB/cosmopedia', 'data/auto_math_text/', 3),
        ('wangrui6/Zhihu-KOL', 'data/', 5), ('m-a-p/COIG-CQIA', '', 60), ('cais/mmlu', 'auxiliary_train/', 1), ('allenai/ai2_arc', 'ARC-', 12), ('allenai/openbookqa', 'main/', 3),
        ('tau/commonsense_qa', 'data/train', 1), ('allenai/sciq', 'data/train', 1), ('allenai/qasc', 'data/train', 1)]
for repo, pre, k in PLAN:
    try:
        fs = pick(repo, pre, k)
        snapshot_download(repo, repo_type='dataset', local_dir=f"{D}/{repo.replace('/', '__')}", allow_patterns=fs, max_workers=8)
        print('DONE', repo, pre, len(fs), flush=True)
    except Exception as e: print('FAIL', repo, pre, str(e)[:120], flush=True)
print('DLK3_DONE', flush=True)
