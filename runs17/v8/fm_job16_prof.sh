#!/bin/bash
# Eval pod (2026-11-15), round 3d: prof_prefill.py (GPU time of serving-size prefills, MoE tiles at 512 tokens, mixed-step
# weight sharing). usage: fm_job16_prof.sh   (through lockrun_v3.sh)
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; CK=/opt/t18/xw23/soup6_21500_26000.f16.pt; P=/opt/t18/fm/port8
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1
[ -s /opt/t18/fm/r4/tgrouped.env ] && . /opt/t18/fm/r4/tgrouped.env
timeout 900 $PY $P/prof_prefill.py $P $CK > /opt/t18/fm/serve/prof_prefill.log 2>&1
echo "$(date -u +%T) FM16 rc=$? $(grep -a -E '^(PROF|MOE5|PROJ5)|Error' /opt/t18/fm/serve/prof_prefill.log | cut -c1-1500 | tr '\n' ' ')"
