#!/bin/bash
# RTX PRO 6000 eval pod: OLMo-protocol radar numbers for one model with olmo_fast.py (packed, FlexAttention on sm_120).
# usage: run_olmo.sh <name> <ckpt> [extra olmo_fast args]   -> /opt/ev/olmo/<name>.json, log /opt/ev/olmo/<name>.log
N=$1; CK=$2; shift 2; O=/opt/ev/olmo; mkdir -p $O; R=/opt/keyframe-v12-20261106; cd $R
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       KF_ATTN=$(cat /opt/ev/ATTN 2>/dev/null || echo flex) TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/opt/ev/venv/bin/python $R/olmo_fast.py --ckpt $CK --out $O/$N.json "$@" > $O/$N.log 2>&1
echo "RUN_OLMO_DONE $N rc=$?" >> $O/$N.log
