#!/bin/bash
# main 12-02: upload Saga 7B base to epode-ai (private) with a fine-grained token read from /opt/hf_home/token_epode_ai (never printed)
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp HF_HUB_ENABLE_HF_TRANSFER=0
D=/opt/pretrain_next/evalsci/models/saga7b_base; S=/opt/tmp/saga7b_base_epodeai; L=/opt/pretrain_next/evalsci/models/upload_saga_base_epodeai.log
mkdir -p $S; for f in $(ls $D); do [ $f = README.md ] || ln -sf $D/$f $S/$f; done
sed 's#Epode/Saga-7B-Base#epode-ai/Saga-7B-Base#g' $D/README.md > $S/README.md
/opt/omni-tide-20261102/.venv/bin/python -c "
from huggingface_hub import HfApi
a=HfApi(token=open('/opt/hf_home/token_epode_ai').read().strip()); r='epode-ai/Saga-7B-Base'
a.create_repo(r, repo_type='model', private=True, exist_ok=True)
a.upload_folder(repo_id=r, folder_path='$S', commit_message='Saga 7B base (x24q pretrained weights)')
i=a.model_info(r, files_metadata=True); print('UPLOADED', r, 'private', i.private, [(s.rfilename, s.size) for s in i.siblings])
" >> $L 2>&1; echo "rc=$? UPLOAD_DONE" >> $L
