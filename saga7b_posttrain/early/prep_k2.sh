#!/bin/bash
# download FineMath-4plus (~2GB), build math/code text, repack K mix at 16k -> data/pack_k2_16k
source /opt/saga_loop/code/env.sh
cd /opt/saga_loop && $PY_TRAIN -I -c "
import os; os.environ['HF_HUB_OFFLINE']='0'
from huggingface_hub import HfApi, snapshot_download
fs=[f for f in HfApi().list_repo_files('HuggingFaceTB/finemath', repo_type='dataset') if f.startswith('finemath-4plus/') and f.endswith('.parquet')]
fs=sorted(fs)[:6]; print('FINEMATH files', fs, flush=True)
snapshot_download('HuggingFaceTB/finemath', repo_type='dataset', local_dir='/opt/saga_loop/dl/code/finemath', allow_patterns=fs, max_workers=8); print('FINEMATH_DL_DONE', flush=True)
" > $L/logs/prep_k2.log 2>&1
$PY_TRAIN $L/code/kmath.py >> $L/logs/prep_k2.log 2>&1
$PY_TRAIN $L/code/lpack3.py $L/code/src_k2.json $L/data/pack_k2_16k --seq 16384 --workers 32 > $L/logs/pack_k2.log 2>&1
echo "PREP_K2_DONE $(grep PACKED $L/logs/pack_k2.log | head -1 | cut -c1-200)" >> $L/logs/prep_k2.log
