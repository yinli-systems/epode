#!/bin/bash
# main 12-02: GPQA-Diamond on x24q itself with the 11-22 protocol (eval_frontier18.py, 5-shot letters, 198 q), GPU1 under the gpu lock.
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets HF_HUB_ENABLE_HF_TRANSFER=0 CUDA_VISIBLE_DEVICES=1
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o BatchMode=yes -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -p <PORT>"; H=root@${POD_IP}
M=/opt/pretrain_next/evalsci/models; L=$M/gpqa_x24q.log; KF=/opt/keyframe-v12-20261106
mkdir -p /opt/evals17/gpqa $M/x24q_native; [ -e /opt/evals17/gpqa/gpqa_diamond.csv ] || ln -s /opt/evalsuite/raw/gpqa_diamond/main/gpqa_diamond.csv /opt/evals17/gpqa/gpqa_diamond.csv
rsync -r --size-only -e "$K" $H:/opt/ws_pull/x24q/x24q.f16.pt $M/x24q_native/ >> $L 2>&1; echo "pulled rc=$?" >> $L
cd $KF && flock /opt/pretrain_next/.gpu_lock /opt/omni-tide-20261102/.venv/bin/python eval_frontier18.py --ckpt $M/x24q_native/x24q.f16.pt --cfg $KF/kf7b65_cfg.json \
   --tasks gpqa_diamond --size small --out $M/gpqa_x24q.json >> $L 2>&1; echo "eval rc=$?" >> $L
python3 -c "import json;d=json.load(open('$M/gpqa_x24q.json'));print('GPQA', json.dumps(d.get('results',{}).get('gpqa_diamond',{}).get('full',d)))" >> $L 2>&1; echo GPQA_DONE >> $L
