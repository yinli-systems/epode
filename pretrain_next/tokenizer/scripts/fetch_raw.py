"""Download modest public samples (raw text sources) and public tokenizers into /opt/pretrain_next/tokenizer/{raw,toks}.
Never reads/prints the HF token: HF_HOME=/opt/hf_home is only used by huggingface_hub internally. Gated repos are skipped.
usage: fetch_raw.py data|toks"""
import os, sys, traceback
from huggingface_hub import hf_hub_download, HfApi
ROOT = '/opt/pretrain_next/tokenizer'
DATA = [  # (repo, file, local subdir)
    ('HuggingFaceFW/fineweb-edu', 'sample/10BT/000_00000.parquet', 'en_fwedu'),
    ('HuggingFaceFW/fineweb-edu', 'sample/10BT/013_00000.parquet', 'en_fwedu'),
    ('wikimedia/wikipedia', '20231101.en/train-00007-of-00041.parquet', 'en_wiki'),
    ('wikimedia/wikipedia', '20231101.zh/train-00001-of-00006.parquet', 'zh_wiki'),
    ('HuggingFaceFW/fineweb-2', 'data/cmn_Hani/train/000_00003.parquet', 'zh_web'),
    ('HuggingFaceFW/fineweb-2', 'data/cmn_Hani/test/000_00000.parquet', 'zh_web_test'),
    ('wikimedia/wikipedia', '20231101.ar/train-00001-of-00007.parquet', 'ar_wiki'),
    ('wikimedia/wikipedia', '20231101.ar/train-00004-of-00007.parquet', 'ar_wiki'),
    ('HuggingFaceFW/fineweb-2', 'data/arb_Arab/train/000_00001.parquet', 'ar_web'),
    ('HuggingFaceFW/fineweb-2', 'data/arb_Arab/test/000_00000.parquet', 'ar_web_test'),
    ('Ali-C137/Hindawi-Books-dataset', 'data/train-00000-of-00003-66985de4ae5a39e3.parquet', 'ar_books'),
    ('ClusterlabAi/101_billion_arabic_words_dataset', '000300.jsonl', 'ar_101b'),
    ('codeparrot/github-code-clean', 'data/train-00011-of-00880.parquet', 'code_gh'),
    ('codeparrot/github-code-clean', 'data/train-00222-of-00880.parquet', 'code_gh'),
    ('codeparrot/github-code-clean', 'data/train-00444-of-00880.parquet', 'code_gh'),
    ('codeparrot/github-code-clean', 'data/train-00666-of-00880.parquet', 'code_gh'),
    ('codeparrot/github-code-clean', 'data/train-00877-of-00880.parquet', 'code_gh'),
    ('EleutherAI/proof-pile-2', 'arxiv/train/arXiv_000.jsonl.zst', 'math_arxiv'),
    ('EleutherAI/proof-pile-2', 'arxiv/test/arXiv_000.jsonl.zst', 'math_arxiv_test'),
    ('open-web-math/open-web-math', 'data/train-00003-of-00114-*.parquet', 'math_owm'),
    ('HuggingFaceTB/finemath', 'finemath-4plus/train-00005-of-00064.parquet', 'math_fine'),
    ('allenai/tulu-3-sft-mixture', 'data/train-00002-of-00006-*.parquet', 'chat_tulu'),
    ('CohereForAI/aya_dataset', 'data/train-00000-of-00001.parquet', 'chat_aya'),
    ('openai/gsm8k', 'main/train-00000-of-00001.parquet', 'num_gsm8k'),
]
TOKS = ['Qwen/Qwen3-8B', 'Qwen/Qwen2.5-7B', 'deepseek-ai/DeepSeek-V3', 'mistralai/Mistral-Nemo-Base-2407', 'FacebookAI/xlm-roberta-base',
        'bigscience/bloom-560m', 'humain-ai/ALLaM-7B-Instruct-preview', 'tiiuae/falcon-h1-7b-base', 'meta-llama/Meta-Llama-3-8B',
        'google/gemma-3-1b-pt', 'inceptionai/jais-family-6p7b']
TOKFILES = ('tokenizer.json', 'tokenizer_config.json', 'tokenizer.model', 'special_tokens_map.json', 'sentencepiece.bpe.model', 'tekken.json',
            'vocab.json', 'merges.txt', 'config.json')
api = HfApi()
if sys.argv[1] == 'data':
    import fnmatch
    for repo, pat, sub in DATA:
        try:
            files = [pat] if '*' not in pat else [f for f in api.list_repo_files(repo, repo_type='dataset') if fnmatch.fnmatch(f, pat)][:1]
            for f in files:
                p = hf_hub_download(repo, f, repo_type='dataset', local_dir=f'{ROOT}/raw/{sub}')
                print('GOT', repo, f, os.path.getsize(p) // 2**20, 'MB', flush=True)
        except Exception as e:
            print('FAIL', repo, pat, type(e).__name__, str(e)[:200], flush=True)
else:
    for repo in TOKS:
        try:
            info = api.model_info(repo)
            if info.gated:
                print('SKIP_GATED', repo, info.gated, flush=True); continue
            have = set(api.list_repo_files(repo))
            for f in TOKFILES:
                if f in have:
                    hf_hub_download(repo, f, local_dir=f'{ROOT}/toks/{repo.replace("/", "__")}')
            print('GOT_TOK', repo, sorted(set(TOKFILES) & have), flush=True)
        except Exception as e:
            print('FAIL', repo, type(e).__name__, str(e)[:200], flush=True)
print('FETCH_DONE', sys.argv[1])
