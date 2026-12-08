#!/bin/bash
# run_gpqa.sh: GPQA Diamond/Main and SuperGPQA 3k,
# three views each (letter0, letter5, cloze0; build_gpqa_tasks.py), on step 10000 (fast path) then Saga x24q (torch path), after the
# step-10000 Paloma/BLiMP chain is done. Reserved eval GPU taken and released like the other side jobs. Results: results/gpqa_local/.
set -u; D=/opt/flag_eval; G=$D/gpqa_local; O=$D/results/gpqa_local; mkdir -p $O; L=$O/run.log; PY=/opt/omni-tide-20261102/.venv/bin/python
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
FAST="EPODE_MODEL_DIR=$D/model_np2 EPODE_MOE_GROUPED=0 EPODE_MOE_TGROUPED=1 EPODE_FUSED_PREFILL=1 EPODE_FUSED_STEP=1 EPODE_MOE_FUSED=1 EPODE_FAST_GEN=1"
TORCH="EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0 EPODE_FAST_GEN=0"
say(){ echo "$(date -u +%T) $*" >> $L; }
until grep -q "LANG_PALOMA_DONE" $D/results/lang_paloma_10000.log 2>/dev/null; do sleep 20; done
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
g=""; while [ -z "$g" ]; do g=$(take_reserved); [ -z "$g" ] && { for c in 2; do mkdir $D/gpu_lock/$c 2>/dev/null && { g=$c; break; }; done; }; [ -z "$g" ] && sleep 5; done
T=$(ls $G/lm_tasks/gpqa_local/*.yaml | xargs -n1 basename | sed 's/.yaml//' | sort | tr '\n' ',' | sed 's/,$//')
for spec in "step10000 $D/ckpt/step_0010000.pt $D/full_C.json fast" "saga_x24q $D/ckpt/saga_x24q.f16.pt $D/saga_kf7b65.json torch"; do
  set -- $spec; [ $4 = fast ] && ENVS=$FAST || ENVS=$TORCH
  say "start $1 on GPU $g"
  env $ENVS FE_INCLUDE=$G/lm_tasks FE_FASTLL=1 FE_MAXBS=64 CUDA_VISIBLE_DEVICES=$g nice -n 5 $PY $D/flag_eval.py $2 $3 $O/$1.json $T 0 auto > $O/$1.log 2>&1
  say "$1 rc=$? $(grep FLAGEVAL $O/$1.log | tr '\n' ' ' | cut -c1-1500)"
done
rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null; say "GPQA_DONE (GPU $g released)"
