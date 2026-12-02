#!/bin/bash
# download one FinePDFs-Edu English parquet (2.9 GB) + list the Chinese part, for threshold analysis
cd /opt/tmp; mkdir -p fpe; export HF_HOME=/opt/fd1t/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp HF_HUB_ENABLE_HF_TRANSFER=0
/opt/fd1t/venv/bin/python - <<'PY' > fpe/dl.log 2>&1
from huggingface_hub import hf_hub_download, HfApi
p = hf_hub_download('HuggingFaceFW/finepdfs-edu', 'data/eng_Latn/train/000_00000.parquet', repo_type='dataset', local_dir='/opt/tmp/fpe')
print('EN_FILE', p)
fs = [f for f in HfApi().list_repo_files('HuggingFaceFW/finepdfs-edu', repo_type='dataset') if f.startswith('data/cmn_Hani/')]
print('ZH_FILES', len(fs), fs[:5])
PY
echo "RC=$?" >> fpe/dl.log
