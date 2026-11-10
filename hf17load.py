"""Robust Hugging Face dataset loading for the decontamination and benchmark-format builders.

Run with HF_HOME=/opt/hf17 (local disk): the shared /workspace cache has empty README/data files written through
geesefs (allenai/ai2_arc's README is 0 bytes there, so `datasets` sees only a 'default' config). Repos that need custom
code (Rowan/hellaswag, allenai/social_i_qa, haonan-li/cmmlu, ...) are read from Hugging Face's own parquet conversion
(revision refs/convert/parquet), never by executing repository code.
"""
import fnmatch
import signal
import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files
from datasets import load_dataset

PARQUET = 'refs/convert/parquet'


def ld(repo, config=None, split='train'):
    """datasets.load_dataset, then the parquet conversion of the same config/split; raises if neither loads."""
    errs = []
    for kw in ({}, {'revision': PARQUET}):
        try:
            # trust_remote_code=False: fail at once instead of the interactive prompt, whose SIGALRM timeout would
            # otherwise fire minutes later in unrelated code
            return (load_dataset(repo, config, split=split, trust_remote_code=False, **kw) if config
                    else load_dataset(repo, split=split, trust_remote_code=False, **kw))
        except Exception as e:
            errs.append(f'{kw.get("revision", "main")}: {type(e).__name__}: {str(e)[:90]}')
        finally:
            signal.alarm(0)
    raise RuntimeError(f'{repo} {config} {split}: ' + ' | '.join(errs))


def files(repo, patterns, revision=None):
    """Rows of every data file in the repo matching any glob pattern (parquet / jsonl / json), as dicts."""
    out = []
    for f in sorted(list_repo_files(repo, repo_type='dataset', revision=revision)):
        if not any(fnmatch.fnmatch(f, p) for p in patterns):
            continue
        p = hf_hub_download(repo, f, repo_type='dataset', revision=revision)
        if f.endswith('.parquet'):
            df = pd.read_parquet(p)
        elif f.endswith('.jsonl'):
            df = pd.read_json(p, lines=True)
        elif f.endswith('.json'):
            df = pd.read_json(p)
        else:
            continue
        out += df.to_dict('records')
    return out
