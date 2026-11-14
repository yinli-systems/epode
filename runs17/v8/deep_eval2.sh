#!/bin/bash
# Eval pod, 2026-11-14, second batch of the deep evaluation of v_eq3: benchmarks lm-eval ships, cached by
# /opt/t18/cache30/cache.py and cache2.py. Starts after deep_eval.sh (DEEP_ALL_DONE) and cache2 (CACHE2_DONE).
#   CMMLU 5-shot; MMLU-Redux (lm-eval has only the generative version); MGSM native CoT 8-shot; IFEval; AGIEval Chinese;
#   HumanEval infilling (plain suffix-then-prefix prompt, no FIM tokens; 20% subset); MMMLU 14 languages (10% subset);
#   INCLUDE-base-44 (43 languages)
# Same rules as deep_eval.sh: one GPU lock hold per step, yield to the next two 1000-step checkpoints.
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
  echo "rc=$rc $(( $(date +%s) - t0 ))s" > $O/$n.done; say "$n rc=$rc $(( ($(date +%s) - t0) / 60 )) min $(grep -a '^FULLEVAL_DONE' $O/$n.log | tail -3 | cut -c1-500 | tr '\n' ' ')"; }
until grep -q DEEP_ALL_DONE $O/run.log 2>/dev/null && grep -q CACHE2_DONE /opt/t18/cache30/cache2.log 2>/dev/null; do sleep 60; done
F="$PY runs17/fulleval7b.py --ckpt $CK --mem-frac 0.6"
INC=$(ls /opt/omni-tide-20261102/.venv/lib/python3.12/site-packages/lm_eval/tasks/include 2>/dev/null > /dev/null; $PY -c "
from lm_eval.tasks import TaskManager; A = sorted(TaskManager().all_tasks)
print(','.join(a for a in A if a.startswith('include_base_44_') and a.count('_') == 3))" 2>/dev/null | tail -1)
step cmmlu $F --out $O/cmmlu --specs cmmlu:5:16
step agieval_cn $F --out $O/agieval_cn --specs agieval_cn:0:16
step ifeval $F --out $O/ifeval --specs ifeval:0:32
step mgsm $F --out $O/mgsm --specs mgsm_cot_native:8:32
step mmlu_redux $F --out $O/mmlu_redux --specs mmlu_redux_generative:5:32
step include $F --out $O/include --specs $INC:0:16
step mmmlu $F --out $O/mmmlu --limit 0.1 --specs mmmlu:0:16
step he_infill $F --out $O/he_infill --limit 0.2 --specs humaneval_infilling:0:64
say DEEP2_ALL_DONE
