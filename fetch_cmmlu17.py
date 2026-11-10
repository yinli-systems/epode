#!/usr/bin/env python3
"""CMMLU test + dev questions for the decontamination index, read from the release zip (the repo's loader is custom
code and it has no parquet conversion). usage: HF_HOME=/opt/hf17 fetch_cmmlu17.py"""
import csv, io, re, zipfile
from huggingface_hub import hf_hub_download
z = zipfile.ZipFile(hf_hub_download('haonan-li/cmmlu', 'cmmlu_v1_0_1.zip', repo_type='dataset'))
n = 0
with open('/opt/evals17/decon/cmmlu.txt', 'w') as f:
    for name in z.namelist():
        if not name.endswith('.csv') or not re.search(r'(^|/)(test|dev)/', name):
            continue
        for row in csv.DictReader(io.TextIOWrapper(z.open(name), encoding='utf-8')):
            parts = [row.get(k, '') for k in ('Question', 'A', 'B', 'C', 'D')]
            t = re.sub(r'\s+', ' ', ' \n '.join(p for p in parts if p)).strip()
            if len(t) >= 8:
                f.write(t[:20000] + '\n'); n += 1
print('DECON3 cmmlu', n, 'items', flush=True)
