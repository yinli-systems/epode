#!/bin/bash
# avg8_fast.sh STEP: same protocol as avg8_ckpt.sh (lm-eval 0.4.13, 0-shot, full sets, acc_norm; WinoGrande/BoolQ acc)
# on the continuation checkpoint, split into 3 processes that run at once: A = hellaswag and C = arc_challenge,arc_easy,openbookqa,sciq on GPU0
# (0.07 memory cap each), B = boolq,winogrande,piqa on GPU1 (0.14 cap: BoolQ passages are long; starts when GPU1 has >= 45 GB free). Results merged.
D=/opt/pretrain_next/dense1b_20261202; S=$(printf %07d $1); mkdir -p $D/eval_ckpts $D/avg8
C=$D/eval_ckpts/cont_step_$S.pt; [ -f $C ] || ln $D/runs/main1b_cont/step_$S.pt $C
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$D/hfshim:/opt/pretrain_next/evalsci/models/verse_base:/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; R=/opt/pretrain_next/evalsci/valsuite/main_eval/run_sdp_safe.py
run(){ g=$1; tag=$2; tasks=$3; frac=$4
  CUDA_VISIBLE_DEVICES=$g $PY $R lm_eval17.py --ckpt $C --cfg $D/cfg_dense1b.json --tok tok17/bpe65536_r1.json --direct --mem-frac $frac --batch 32 \
    --tasks $tasks --out $D/avg8/cont_step_${S}_$tag.json > $D/avg8/cont_step_${S}_$tag.log 2>&1; echo "RC=$?" >> $D/avg8/cont_step_${S}_$tag.log; }
run 0 A hellaswag 0.07 &
run 0 C arc_challenge,arc_easy,openbookqa,sciq 0.07 &
( while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1) -lt 45000 ]; do sleep 15; done; run 1 B boolq,winogrande,piqa 0.14 ) &
wait
$PY - <<PY > $D/avg8/cont_step_$S.txt 2>&1
import json
m = {}
for t in "ABC":
    r = json.load(open('$D/avg8/cont_step_${S}_' + t + '.json'))['results']
    m.update({k: r[k].get('acc,none' if k in ('winogrande', 'boolq') else 'acc_norm,none', r[k].get('acc,none')) * 100 for k in r})
print('AVG8', round(sum(m.values()) / len(m), 2), len(m), json.dumps({k: round(v, 2) for k, v in m.items()}))
PY
cat $D/avg8/cont_step_$S.txt
