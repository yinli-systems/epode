#!/bin/bash
# run_fresh_backfill.sh: fresh-text BPB
# (fresh_bpb.py on the frozen fresh_bpb_v1 set) for checkpoints evaluated before the set existed: flagship step 3000 and 4000 (full_C.json)
# and Saga's final base x24q (saga_kf7b65.json), on ONE claimed A40 of EVAL_GPUS with the same claim/hold/yield rules as run_step_eval.sh.
set -u; D=/opt/flag_eval; R=$D/results; L=$R/fresh_bpb.log; PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/opt/cache/triton \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
say(){ echo "$(date -u +%T) backfill $*" >> $L; }
foreign_on(){ local u; u=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$1 '$1 == g {print $2}')
  nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$u -v k=$2 '$2 == u && $1 != k {print $1}'; }
claim(){ while :; do
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " '$2 < 1024 && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }
    done; sleep 2; done; }
say "waiting for a free GPU of [$EVAL_GPUS]"; wp=$$
while :; do g=$(claim)
  CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $wp 0.9 >> $R/hold.log 2>&1 & hp=$!
  sleep 10; [ -z "$(foreign_on $g $hp)" ] && break
  say "GPU $g also taken by another job, yield"; kill $hp; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g; sleep 5; done
say "claimed GPU $g"
for spec in "3000 $D/ckpt/step_0003000.pt $D/full_C.json" "4000 $D/ckpt/step_0004000.pt $D/full_C.json" "saga_x24q $D/ckpt/saga_x24q.f16.pt $D/saga_kf7b65.json"; do
  set -- $spec; [ -s $R/fresh_bpb_$1.json ] && continue
  CUDA_VISIBLE_DEVICES=$g $PY $D/fresh_bpb.py $2 $3 $D/fresh_bpb_v1 $R/fresh_bpb_$1.json > $R/fresh_bpb_$1.log 2>&1
  echo "$(date -u +%T) $1 rc=$? $(grep FRESHBPB $R/fresh_bpb_$1.log | cut -c1-700)" >> $L
done
kill $hp 2>/dev/null; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g; say "FRESH_BACKFILL_DONE (GPU $g released)"
