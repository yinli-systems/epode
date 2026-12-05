#!/bin/bash
# run_epodecode_calib.sh (eval pod; 2026-12-05): first difficulty calibration of EpodeCode v1 (400 problems, pass@1 greedy) on the
# flagship step-8000 checkpoint (np2 fast path, the eval default) and Saga x24q (torch path). One claimed GPU (the reserved one first,
# else a free one of EVAL_GPUS; GPUs 0,1,3,4 belong to other projects and are only used if idle). Stops before the step-9000 eval
# needs the GPU: it only starts a model if EVAL_DONE for 9000 is absent and the checkpoint has not arrived yet.
set -u; D=/opt/flag_eval; T=$D/tasks_epodecode; O=$D/results/epodecode; mkdir -p $O; L=$O/calib.log
PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"2"}; FORCE_GPUS=${FORCE_GPUS:-2}
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_ALLOW_CODE_EVAL=1 \
  PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv FE_INCLUDE=$T FE_MAXBS=32
FAST="EPODE_MODEL_DIR=$D/model_np2 EPODE_MOE_GROUPED=0 EPODE_MOE_TGROUPED=1 EPODE_FUSED_PREFILL=1 EPODE_FUSED_STEP=1 EPODE_MOE_FUSED=1 EPODE_FAST_GEN=1"
TORCH="EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0 EPODE_FAST_GEN=0"
say(){ echo "$(date -u +%T) $*" >> $L; }
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
claim(){ while :; do g=$(take_reserved); [ -n "$g" ] && { echo $g; return; }
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " -v F=" $FORCE_GPUS " '($2 < 1024 || (index(F, " " $1 " ") && $2 < 4096)) && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done; sleep 5; done; }
g=$(claim); say "epodecode calibration on GPU $g"
for spec in "0008000 $D/ckpt/step_0008000.pt $D/full_C.json fast" "saga_x24q $D/ckpt/saga_x24q.f16.pt $D/saga_kf7b65.json torch"; do
  set -- $spec; [ -s $O/epodecode_$1.json ] && continue
  if [ -f $D/ckpt/step_0009000.pt ] && ! grep -q "EVAL_DONE step 0009000" $D/results/step_0009000/progress.log 2>/dev/null; then say "step 9000 checkpoint is here: stopping before $1"; break; fi
  if [ $4 = fast ]; then ENVS=$FAST; else ENVS=$TORCH; fi
  env $ENVS CUDA_VISIBLE_DEVICES=$g $PY $D/flag_eval.py $2 $3 $O/epodecode_$1.json epodecode 0 auto > $O/epodecode_$1.log 2>&1
  say "$1 rc=$? $(grep FLAGEVAL $O/epodecode_$1.log | tr '\n' ' ' | cut -c1-600)"
done
rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null; say "EPODECODE_CALIB_DONE (GPU $g released)"
