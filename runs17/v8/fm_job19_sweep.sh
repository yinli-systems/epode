#!/bin/bash
# Eval pod (2026-11-15), round 3d: mixed_sweep.py (expert GEMM choice in the mixed step, profile).
# usage: fm_job19_sweep.sh   (through lockrun_v3.sh)
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; CK=/opt/t18/xw23/soup6_21500_26000.f16.pt; P=/opt/t18/fm/port8
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1
[ -s /opt/t18/fm/r4/tgrouped.env ] && . /opt/t18/fm/r4/tgrouped.env
timeout 1500 $PY $P/mixed_sweep.py $P $CK > /opt/t18/fm/serve/mixed_sweep.log 2>&1
echo "$(date -u +%T) FM19 rc=$? $(grep -a -E '^(SWEEP|MIXPROF)|Error|error' /opt/t18/fm/serve/mixed_sweep.log | cut -c1-1500 | tr '\n' ' ')"
