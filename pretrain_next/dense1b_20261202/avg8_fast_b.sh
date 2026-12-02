#!/bin/bash
# avg8_fast_b.sh STEP: part B (boolq, winogrande, piqa) retry on GPU1 with a 0.14 memory cap once part C has finished there; then merge A+B+C.
D=/opt/pretrain_next/dense1b_20261202; S=$(printf %07d $1); C=$D/eval_ckpts/cont_step_$S.pt
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$D/hfshim:/opt/pretrain_next/evalsci/models/verse_base:/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python
until grep -q "^RC=" $D/avg8/cont_step_${S}_C.log; do sleep 10; done
while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1) -lt 45000 ]; do sleep 15; done
mv $D/avg8/cont_step_${S}_B.log $D/avg8/cont_step_${S}_B_oom_gpu0.log
CUDA_VISIBLE_DEVICES=1 $PY /opt/pretrain_next/evalsci/valsuite/main_eval/run_sdp_safe.py lm_eval17.py --ckpt $C --cfg $D/cfg_dense1b.json --tok tok17/bpe65536_r1.json \
  --direct --mem-frac 0.14 --batch 32 --tasks boolq,winogrande,piqa --out $D/avg8/cont_step_${S}_B.json > $D/avg8/cont_step_${S}_B.log 2>&1; echo "RC=$?" >> $D/avg8/cont_step_${S}_B.log
until grep -q "^RC=" $D/avg8/cont_step_${S}_A.log; do sleep 10; done
$PY - <<PY > $D/avg8/cont_step_$S.txt 2>&1
import json
m = {}
for t in "ABC":
    r = json.load(open('$D/avg8/cont_step_${S}_' + t + '.json'))['results']
    m.update({k: r[k].get('acc,none' if k in ('winogrande', 'boolq') else 'acc_norm,none', r[k].get('acc,none')) * 100 for k in r})
print('AVG8', round(sum(m.values()) / len(m), 2), len(m), json.dumps({k: round(v, 2) for k, v in m.items()}))
PY
cat $D/avg8/cont_step_$S.txt
