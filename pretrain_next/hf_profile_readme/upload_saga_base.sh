#!/bin/bash
# main 12-02. Caches forced to /opt. Never touches /workspace.
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp HF_HUB_ENABLE_HF_TRANSFER=0
D=/opt/pretrain_next/evalsci/models/saga7b_base; L=/opt/pretrain_next/evalsci/models/upload_saga_base.log
cp /opt/pretrain_next/evalsci/models/Saga-7B-Base_README.md $D/README.md
(cd $D && md5sum config.json configuration_epode.py generation_config.json model.safetensors modeling_epode.py tokenizer.json tokenizer_config.json > MD5SUMS)
/opt/omni-tide-20261102/.venv/bin/python -c "
from huggingface_hub import HfApi
a=HfApi(); r='Epode/Saga-7B-Base'
a.create_repo(r, repo_type='model', private=True, exist_ok=True)
a.upload_folder(repo_id=r, folder_path='$D', commit_message='Saga 7B base (x24q pretrained weights)')
i=a.model_info(r, files_metadata=True); print('UPLOADED', r, 'private', i.private, [(s.rfilename, s.size) for s in i.siblings])
" >> $L 2>&1; echo "rc=$? UPLOAD_DONE" >> $L
