#!/bin/bash
# Eval pod (2026-11-15), review round: kernel ablations with the unchanged bench_speed.py (prefill 8x2048 / 32x512, decode
# b1 / b32), one EPODE_* switch off at a time from the defaults (port11 modeling_epode.py = round 3 kernels).
# usage: fm_job24_ablate_offline.sh "<name>|<env assignments>" ...   -> /opt/t18/fm/abl_off/<name>.json
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; CK=${CK:-/opt/t18/xw23/soup6_21500_26000.f16.pt}; P=/opt/t18/fm/port11
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1
[ -s /opt/t18/fm/r4/tgrouped.env ] && . /opt/t18/fm/r4/tgrouped.env
O=/opt/t18/fm/abl_off; mkdir -p $O
for cfg in "$@"; do
  IFS='|' read -r NAME ENVS <<< "$cfg"
  env $ENVS timeout 1200 $PY $P/run_port.py $P /opt/t18/bench_speed.py --ckpt $CK --label "ablation $NAME [$ENVS]" --out $O/$NAME.json > $O/$NAME.log 2>&1
  echo "$(date -u +%T) FM24 $NAME [$ENVS] rc=$? $(python3 -c "
import json, sys
d = json.load(open(sys.argv[1])); print(json.dumps({k: v for k, v in d.items() if any(x in k for x in ('prefill', 'decode'))})[:600])" $O/$NAME.json 2>&1 | tail -1)"
done
