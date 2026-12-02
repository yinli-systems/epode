#!/bin/bash
# avg8_ckpt.sh STEP：lm-eval 0.4.13 0-shot 全量 8 项（和模型卡同口径：acc_norm，WinoGrande/BoolQ 用 acc），GPU1 与训练共用（显存上限 20%）。
# checkpoint 先硬链接到 eval_ckpts/（不占空间，防止保留循环删掉）。
D=/opt/pretrain_next/dense1b_20261202; S=$(printf %07d $1); mkdir -p $D/eval_ckpts $D/avg8
C=$D/eval_ckpts/step_$S.pt; [ -f $C ] || ln $D/runs/main1b/step_$S.pt $C
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$D/hfshim:/opt/pretrain_next/evalsci/models/verse_base:/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
cd /opt/keyframe-v12-20261106
CUDA_VISIBLE_DEVICES=1 /opt/omni-tide-20261102/.venv/bin/python /opt/pretrain_next/evalsci/valsuite/main_eval/run_sdp_safe.py lm_eval17.py \
  --ckpt $C --cfg $D/cfg_dense1b.json --tok tok17/bpe65536_r1.json --direct --mem-frac 0.2 --batch ${BATCH:-32} \
  --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq --out $D/avg8/step_$S.json > $D/avg8/step_$S.log 2>&1
echo "RC=$?" >> $D/avg8/step_$S.log
/opt/omni-tide-20261102/.venv/bin/python - <<PY >> $D/avg8/step_$S.log 2>&1
import json
r = json.load(open('$D/avg8/step_$S.json'))['results']
m = {t: r[t].get('acc,none' if t in ('winogrande', 'boolq') else 'acc_norm,none', r[t].get('acc,none')) * 100 for t in r}
print('AVG8', round(sum(m.values()) / len(m), 2), json.dumps({k: round(v, 2) for k, v in m.items()}))
PY
