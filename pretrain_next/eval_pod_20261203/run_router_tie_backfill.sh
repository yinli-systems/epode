#!/bin/bash
# run_router_tie_backfill.sh: router_tie_probe.py on step 8000, step 7000 and Saga x24q,
# after the step-8000 eval (EVAL_DONE). From step 9000 on it runs inside run_step_eval.sh. One claimed GPU (the reserved one first, else a free
# one of EVAL_GPUS). Flagship checkpoints on the np2 fast path (the eval default), Saga on the torch path (np2 is validated on the flagship
# config only). Results in results/router_tie_<name>.json, summary lines in results/router_tie.log.
set -u; D=/opt/flag_eval; O=$D/results; L=$O/router_tie.log
PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}; FORCE_GPUS=${FORCE_GPUS:-2}
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home TRITON_CACHE_DIR=/opt/cache/triton \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FAST="EPODE_MODEL_DIR=$D/model_np2 EPODE_MOE_GROUPED=0 EPODE_MOE_TGROUPED=1 EPODE_FUSED_PREFILL=1 EPODE_FUSED_STEP=1 EPODE_MOE_FUSED=1 EPODE_FAST_GEN=1"
TORCH="EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0 EPODE_FAST_GEN=0"
say(){ echo "$(date -u +%T) $*" >> $L; }
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
claim(){ while :; do g=$(take_reserved); [ -n "$g" ] && { echo $g; return; }
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " -v F=" $FORCE_GPUS " '($2 < 1024 || (index(F, " " $1 " ") && $2 < 4096)) && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done; sleep 2; done; }
until grep -q "EVAL_DONE step 0008000" $O/step_0008000/progress.log 2>/dev/null; do sleep 30; done
g=$(claim); say "router tie backfill on GPU $g"
CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $$ 0.9 >> $O/router_tie_hold.log 2>&1 & hp=$!
for spec in "0008000 $D/ckpt/step_0008000.pt $D/full_C.json fast" "0007000 $D/ckpt/step_0007000.pt $D/full_C.json fast" "saga_x24q $D/ckpt/saga_x24q.f16.pt $D/saga_kf7b65.json torch"; do
  set -- $spec; [ -s $O/router_tie_$1.json ] && continue; [ -f $2 ] || { say "$1: no checkpoint $2"; continue; }
  if [ $4 = fast ]; then ENVS=$FAST; else ENVS=$TORCH; fi
  env $ENVS CUDA_VISIBLE_DEVICES=$g $PY $D/router_tie_probe.py $2 $3 $O/router_tie_$1.json > $O/router_tie_$1.log 2>&1
  say "$1 rc=$? $(grep ROUTERTIE $O/router_tie_$1.log | cut -c1-700)"
done
kill $hp 2>/dev/null; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null; say "ROUTER_TIE_BACKFILL_DONE (GPU $g released)"
