#!/bin/bash
# run_probe_step.sh STEP: the 120-question capability
# probe (capability_probe.py: knowledge, reasoning, arithmetic, word problems, executed code, open-ended chat) on one step's export, after that
# step's eval has finished. GPU: the reserved one first (same take_reserved as run_step_eval.sh), else a free one of EVAL_GPUS, else GPU 2 if it
# only holds a small placeholder. Same hold / foreign check; releases everything at the end.
set -u; STEP=$1; S=$(printf %07d $STEP); D=/opt/flag_eval; O=$D/results/capability; mkdir -p $O; L=$O/probe_step$S.log
PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}; FORCE_GPUS=${FORCE_GPUS:-2}
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/opt/cache/triton \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
say(){ echo "$(date -u +%T) $*" >> $L; }
until grep -q "EVAL_DONE step $S" $D/results/step_$S/progress.log 2>/dev/null; do sleep 10; done
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
claim(){ while :; do g=$(take_reserved); [ -n "$g" ] && { echo $g; return; }
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " -v F=" $FORCE_GPUS " '($2 < 1024 || (index(F, " " $1 " ") && $2 < 4096)) && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done; sleep 2; done; }
g=$(claim); say "probe step $STEP on GPU $g"
CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $$ 0.9 >> $O/hold.log 2>&1 & hp=$!
CUDA_VISIBLE_DEVICES=$g $PY $D/capability_probe.py $D/ckpt/step_$S.pt $O/probe_step$S.json $O/probe_step$S.md >> $L 2>&1; say "rc=$? $(grep PROBE_DONE $L | cut -c1-600)"
kill $hp 2>/dev/null; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g; rmdir $D/reserve/take_$g 2>/dev/null; say "PROBE_STEP_DONE (GPU $g released)"
