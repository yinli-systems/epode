#!/usr/bin/env python3
"""OpenStax textbooks (crumb/openstax-text, CC-BY 4.0, one .txt per book) -> norm/en_ref/openstax/part-*.jsonl.zst.
Books are split at paragraph boundaries into ~16k-char sections (document order kept); non-English books are dropped later by filter_docs' lid."""
import os, sys
sys.path.insert(0, '/opt/fd1t/code/pipeline/lib'); sys.path.insert(0, '/opt/fd1t/code')
from normlib import ShardWriter
from huggingface_hub import HfApi, hf_hub_download
REPO = 'crumb/openstax-text'; OUT = '/opt/fd1t/norm/en_ref/openstax'; os.makedirs(OUT, exist_ok=True)
files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type='dataset') if f.startswith('data/') and f.endswith('.txt'))
w = ShardWriter(OUT, 'openstax', 'en_ref', 'cc-by-4.0 (OpenStax)', REPO, selection='all books; ~16k-char sections', shard_tag='part-openstax')
n = 0
for f in files:
    t = open(hf_hub_download(REPO, f, repo_type='dataset', local_dir='/opt/tmp/openstax'), encoding='utf-8', errors='replace').read()
    book = os.path.basename(f)[:-4]; paras = [p for p in t.split('\n\n') if p.strip()]; buf = []; size = 0; k = 0
    for p in paras + [None]:
        if p is None or (size + len(p) > 16000 and buf):
            if buf:
                w.add(text='\n\n'.join(buf), lang='en', orig_id=f'{book}#{k}', url=f'https://huggingface.co/datasets/{REPO}/blob/main/{f}', meta={'book': book, 'section': k}); k += 1; n += 1
            buf, size = [], 0
        if p is not None: buf.append(p); size += len(p)
    print(book, k, 'sections', flush=True)
w.close(); print('OPENSTAX_DONE', len(files), 'books', n, 'sections')
