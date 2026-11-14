#!/bin/bash
# Eval pod (2026-11-14): serving-engine debug in process (tools/fastmoe/engine_debug.py): Engine variants vs generate().
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; CK=/opt/t18/xw23/soup6_21500_26000.f16.pt; P=/opt/t18/fm/port5
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -s /opt/t18/fm/r4/tgrouped.env ] && . /opt/t18/fm/r4/tgrouped.env
timeout 600 $PY $P/engine_debug2.py $P $CK > /opt/t18/fm/engine_debug2.log 2>&1
echo "$(date -u +%T) FM10 debug2 rc=$? $(grep -a -E "^VARIANT2|Error" /opt/t18/fm/engine_debug2.log | cut -c1-300 | tr '\n' ' ')"
