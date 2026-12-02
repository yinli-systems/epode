#!/bin/bash
# main 12-02: upload Saga-7B-Instruct mix07 weights to epode-ai/Saga-7B-Instruct (private); keep the HF README.
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp HF_HUB_ENABLE_HF_TRANSFER=0
D=/opt/saga_math/init/Saga-7B-Instruct_mix07; L=/opt/pretrain_next/evalsci/models/upload_saga_instruct.log
cd $D && md5sum -c MD5SUMS >> $L 2>&1 || { echo "MD5_FAIL" >> $L; exit 1; }
/opt/omni-tide-20261102/.venv/bin/python -c "
from huggingface_hub import HfApi
a=HfApi(token=open('/opt/hf_home/token_epode_ai').read().strip()); r='epode-ai/Saga-7B-Instruct'
a.upload_folder(repo_id=r, folder_path='$D', allow_patterns=['*.safetensors','*.json','*.py','MD5SUMS'], ignore_patterns=['__pycache__/*','README.md'],
                commit_message='Add Saga-7B-Instruct weights (mix07: 0.7 x aggregated + 0.3 x round-3, as described in this card)')
i=a.model_info(r, files_metadata=True); print('UPLOADED', r, 'private', i.private, [(s.rfilename, s.size) for s in i.siblings])
" >> $L 2>&1; echo "rc=$? UPLOAD_DONE" >> $L
