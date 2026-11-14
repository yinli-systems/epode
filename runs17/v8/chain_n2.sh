#!/bin/bash
# Pod N, one heavy job at a time: wait for the v8 repair build, rebuild swallow_math_qa with the fixed nav rule
# (the first build also removed legitimate repeated math lines), (the FineWeb-Edu 4+ expansion of this pod is built on the eval pod).
cd /opt/t18/v8; PY=/opt/omni-tide-20261102/.venv/bin/python
export KF19_ROOT=/opt/data27 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1
until grep -q "BUILD28_DONE\|Traceback" build28_w0.log; do sleep 60; done
grep -q Traceback build28_w0.log && { echo "CHAIN_N: v8 build failed, stopping"; exit 1; }
d=/opt/data28/out/swallow_math_qa_v8
[ -d "$d" ] && rm -rf -- "$d" && echo "$(date -u +%T) removed $d (built with the first nav rule)"
nice -n 19 $PY /opt/t18/stage_v8/build28.py w0 swallow_math_qa_v7:nav >> build28_w0.log 2>&1 || { echo "CHAIN_N: nav rebuild failed"; exit 1; }
echo "$(date -u +%T) CHAIN_N2_DONE"
