#!/bin/bash
# Eval pod, 2026-11-15: reruns of two deep-eval steps of v_eq3.
#   mc0c   mc0b failed: lighteval/siqa (social_iqa) was not cached and the pod runs offline. Waits until all eight
#          task datasets load offline (cached by a separate online job), then runs them. LogiQA is left out: EleutherAI/logiqa
#          is a loading-script dataset that cannot be cached; AGIEval already has logiqa_en.
#   mbpp_plus3  the first run used 0 shots; lm-eval's mbpp_plus inherits mbpp's 3-shot [BEGIN]/[DONE] prompt, and with 0
#          shots the model never learns the format (0.79%). Standard setting is 3 shots, same as mbpp.
# Same GPU rules as deep_eval.sh: one lock hold per step, yield to the next two 1000-step checkpoints.
R=/opt/keyframe-v12-20261106; O=/opt/t18/deep; CK=/opt/t18/soup2728/v_eq3.f16.pt; cd $R || exit 1
PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1
say() { echo "$(date -u +%T) DEEP $*" >> $O/run.log; }
pending() { local d s n; d=$(ls -d /opt/t18/avg8q/res_avg_*/DONE 2>/dev/null | sed 's/.*res_avg_\([0-9]*\).*/\1/' | sort -n | tail -1); d=${d:-29000}
  for s in $((d + 1000)) $((d + 2000)); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
gpu() { while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; "$@" ) 9> /opt/t18/gpu.lock; rc=$?; [ $rc = 75 ] || return $rc; sleep 5; done; }
step() { n=$1; shift; [ -s $O/$n.done ] && return; t0=$(date +%s); gpu "$@" > $O/$n.log 2>&1; rc=$?
  echo "rc=$rc $(( $(date +%s) - t0 ))s" > $O/$n.done; say "$n rc=$rc $(( ($(date +%s) - t0) / 60 )) min $(grep -a '^FULLEVAL_DONE' $O/$n.log | tail -8 | cut -c1-300 | tr '\n' ' ')"; }
T=commonsense_qa,social_iqa,mathqa,medmcqa,medqa_4options,race,lambada_openai
until $PY -c "
from lm_eval.tasks import TaskManager; tm = TaskManager()
for t in '$T'.split(','): tm.load([t])" > /dev/null 2>&1; do sleep 120; done
say "mc0c datasets load offline"
F="$PY runs17/fulleval7b.py --ckpt $CK --mem-frac 0.6"
step mbpp_plus3 $F --out $O/mbpp_plus3 --specs mbpp_plus:3:32
step mc0c $F --out $O/mc0c --specs commonsense_qa,social_iqa,mathqa,medmcqa,medqa_4options,race:0:16 lambada_openai:0:16
say RERUN_MC0C_DONE
