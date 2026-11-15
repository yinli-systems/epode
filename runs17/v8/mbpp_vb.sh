#!/bin/bash
# Eval pod, 2026-11-15: MBPP (3-shot) for v_b, the radar model, so the radar's code axes use v_b like every other axis
# (v_b's HumanEval comes from its full eval). Same fulleval7b settings as the deep evaluation. Starts after copa_run.sh.
R=/opt/keyframe-v12-20261106; O=/opt/t18/copa; cd $R || exit 1; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1
pending() { local d s n; d=$(ls -d /opt/t18/avg8q/res_avg_*/DONE 2>/dev/null | sed 's/.*res_avg_\([0-9]*\).*/\1/' | sort -n | tail -1); d=${d:-29000}
  for s in $((d + 1000)) $((d + 2000)); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
until grep -q COPA_DONE $O/run.log 2>/dev/null; do sleep 60; done
while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; $PY runs17/fulleval7b.py --ckpt /opt/t18/soup2728/v_b.f16.pt --out $O/mbpp_v_b --mem-frac 0.5 --specs mbpp:3:32 mbpp_plus:3:32 > $O/mbpp_v_b.log 2>&1 ) 9> /opt/t18/gpu.lock
  rc=$?; [ $rc = 75 ] || break; sleep 5; done
echo "$(date -u +%T) COPA mbpp_v_b rc=$rc $(grep -a '^FULLEVAL_DONE' $O/mbpp_v_b.log | cut -c1-200 | tr '\n' ' ')" >> $O/run.log
