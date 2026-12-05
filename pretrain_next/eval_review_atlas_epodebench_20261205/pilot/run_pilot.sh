#!/bin/bash
# run_pilot.sh: Epode-bench quick split (240 math + 120 code) on one flagship checkpoint,
# base-model formats from build_pilot.py. Takes the reserved eval GPU exactly like test_epodecode_unit.sh and releases it after.
# Usage: bash run_pilot.sh CKPT TAG [FE_LIMIT] ; env PILOT_CFG (default full_C.json) and PILOT_TORCH=1 for non-flagship models (Saga)
set -u; D=/opt/flag_eval; P=$D/pilot_epodebench; CK=$1; TAG=$2; LIM=${3:-}
mkdir -p $P/results; L=$P/results/pilot_$TAG.log
PY=/opt/omni-tide-20261102/.venv/bin/python
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "${PILOT_TORCH:-0}" = 1 ]; then export EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0 EPODE_FAST_GEN=0; BS=auto; MAXBS=32
else export EPODE_MODEL_DIR=$D/model_np2 EPODE_MOE_GROUPED=0 EPODE_MOE_TGROUPED=1 EPODE_FUSED_PREFILL=1 EPODE_FUSED_STEP=1 EPODE_MOE_FUSED=1 EPODE_FAST_GEN=1; BS=64; MAXBS=0; fi
CFG=${PILOT_CFG:-$D/full_C.json}
export PILOT_LOG=$P/results/gen_$TAG.jsonl; rm -f $PILOT_LOG
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
g=""; while [ -z "$g" ]; do g=$(take_reserved); [ -z "$g" ] && { for c in 2; do mkdir $D/gpu_lock/$c 2>/dev/null && { g=$c; break; }; done; }; [ -z "$g" ] && sleep 5; done
T=$(ls $P/lm_tasks/epodebench_pilot/*.yaml | xargs -n1 basename | sed 's/.yaml//' | grep -E "${PILOT_TASKS:-.}" | sort | tr '\n' ',' | sed 's/,$//')
echo "$(date -u +%T) start $TAG on GPU $g ckpt $CK limit '${LIM}' tasks $T" >> $L; t0=$(date +%s)
env FE_INCLUDE=$P/lm_tasks FE_MAXBS=$MAXBS ${LIM:+FE_LIMIT=$LIM} CUDA_VISIBLE_DEVICES=$g nice -n 5 $PY $D/flag_eval.py $CK $CFG $P/results/pilot_$TAG.json $T 0 $BS > $P/results/pilot_$TAG.out 2>&1
echo "$(date -u +%T) rc=$? $(( $(date +%s) - t0 )) s" >> $L; grep FLAGEVAL $P/results/pilot_$TAG.out >> $L
rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null
echo "$(date -u +%T) released GPU $g" >> $L
