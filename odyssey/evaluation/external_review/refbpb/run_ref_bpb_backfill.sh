#!/bin/bash
# run_ref_bpb_backfill.sh: ref_bpb.py on the checkpoints still on the pod (9000, 10000)
# and Saga x24q as a reference, on the reserved eval GPU (taken and released like test_epodecode_unit.sh). Results: results/ref_bpb_*.json,
# summary lines in results/ref_bpb.log.
set -u; D=/opt/flag_eval; PY=/opt/omni-tide-20261102/.venv/bin/python; L=$D/results/ref_bpb.log
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FAST="EPODE_MODEL_DIR=$D/model_np2 EPODE_MOE_GROUPED=0 EPODE_MOE_TGROUPED=1 EPODE_FUSED_PREFILL=1 EPODE_FUSED_STEP=1 EPODE_MOE_FUSED=1 EPODE_FAST_GEN=1"
TORCH="EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0 EPODE_FAST_GEN=0"
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
g=""; while [ -z "$g" ]; do g=$(take_reserved); [ -z "$g" ] && { for c in 2; do mkdir $D/gpu_lock/$c 2>/dev/null && { g=$c; break; }; done; }; [ -z "$g" ] && sleep 5; done
for tag in ${TAGS:-0009000 0010000 saga_x24q}; do
  if [ $tag = saga_x24q ]; then CK=$D/ckpt/saga_x24q.f16.pt; CFG=$D/saga_kf7b65.json; ENVS=$TORCH; STEP=saga_x24q; else CK=$D/ckpt/step_$tag.pt; CFG=$D/full_C.json; ENVS=$FAST; STEP=$((10#$tag)); fi
  [ -f $CK ] || { echo "$(date -u +%T) $tag: no checkpoint" >> $L; continue; }
  env $ENVS CUDA_VISIBLE_DEVICES=$g nice -n 5 $PY $D/ref_bpb.py $CK $CFG $D/ref_bpb_v1/items_math.jsonl $D/tasks_epodecode/data $D/results/ref_bpb_$STEP.json > $D/results/ref_bpb_$STEP.log 2>&1
  echo "$(date -u +%T) $STEP rc=$? $(grep REFBPB $D/results/ref_bpb_$STEP.log | tr '\n' ' ' | cut -c1-900)" >> $L
done
rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null; echo "$(date -u +%T) backfill done, GPU $g released" >> $L
