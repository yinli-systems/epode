#!/usr/bin/env python3
"""Third pass for the decontamination texts: the test sets the first two passes missed because of the broken shared
cache or repository code (ARC-Challenge, ARC-Easy, CMMLU, MBPP+, LiveCodeBench). Reads data files directly.
usage: HF_HOME=/opt/hf17 fetch_decon17c.py"""
import re
import fetch_decon17 as F
from hf17load import files, PARQUET
OUT = '/opt/evals17/decon'
JOBS = [('arc_c', 'allenai/ai2_arc', ['ARC-Challenge/test-*', 'ARC-Challenge/validation-*'], None),
        ('arc_e', 'allenai/ai2_arc', ['ARC-Easy/test-*', 'ARC-Easy/validation-*'], None),
        ('cmmlu', 'haonan-li/cmmlu', ['*/test/*.parquet', '*/dev/*.parquet'], PARQUET),
        ('mbppplus', 'evalplus/mbppplus', ['*.parquet', '*.jsonl'], None),
        ('livecodebench', 'livecodebench/code_generation_lite', ['test*.jsonl'], None)]
for name, repo, pats, rev in JOBS:
    try:
        rows = files(repo, pats, rev)
    except Exception as e:
        print('DECON3_FAIL', name, type(e).__name__, str(e)[:160], flush=True); continue
    n = 0
    with open(f'{OUT}/{name}.txt', 'w') as f:
        for row in rows:
            parts = [t for k in F.TXT_KEYS if k in row for t in F.texts(row[k]) if isinstance(t, str) and len(t.strip()) >= 8]
            if parts:
                f.write(re.sub(r'\s+', ' ', ' \n '.join(parts)).strip()[:20000] + '\n'); n += 1
    print('DECON3', name, n, 'items from', len(rows), 'rows', flush=True)
print('DECON3_DONE', flush=True)
