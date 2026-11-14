#!/bin/bash
# Eval pod: OLMo-style unconditional normalization (unc_score.py) on v_eq3, under /opt/t18/gpu.lock, yielding to our
# pending checkpoints. Result /opt/t18/unc/v_eq3.json, log /opt/t18/unc/run.log
R=/opt/keyframe-v12-20261106; O=/opt/t18/unc; mkdir -p $O; cd $R || exit 1; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1
pending() { local s n; for s in $(seq 27000 1000 71000); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; while pgrep -f 'fulleval7b.py --ckpt' > /dev/null; do sleep 60; done
    $PY /opt/t18/unc/unc_score.py --ckpt /opt/t18/soup2728/v_eq3.f16.pt --out $O/v_eq3.json --mem-frac 0.6 ) 9> /opt/t18/gpu.lock
  rc=$?; [ $rc = 75 ] || break; sleep 5; done
echo "UNC_RUN rc=$rc"
