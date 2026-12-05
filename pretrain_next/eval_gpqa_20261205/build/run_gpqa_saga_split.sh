#!/bin/bash
# run_gpqa_saga_split.sh: Saga x24q, GPQA Diamond/Main first (6 small tasks), then
# SuperGPQA 3k (3 tasks), on the reserved eval GPU after run_gpqa.sh has released it. Same tasks and settings as run_gpqa.sh.
set -u; D=/opt/flag_eval; G=$D/gpqa_local; O=$D/results/gpqa_local; L=$O/run.log; PY=/opt/omni-tide-20261102/.venv/bin/python
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
TORCH="EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0 EPODE_FAST_GEN=0"
say(){ echo "$(date -u +%T) $*" >> $L; }
until grep -q "GPQA_DONE" $L 2>/dev/null; do sleep 3; done
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
g=""; while [ -z "$g" ]; do g=$(take_reserved); [ -z "$g" ] && { for c in 2; do mkdir $D/gpu_lock/$c 2>/dev/null && { g=$c; break; }; done; }; [ -z "$g" ] && sleep 3; done
for part in gpqa supergpqa; do
  T=$(ls $G/lm_tasks/gpqa_local/*.yaml | xargs -n1 basename | sed 's/.yaml//' | grep "^${part}" | sort | tr '\n' ',' | sed 's/,$//')
  [ $part = gpqa ] && T=$(echo $T | tr ',' '\n' | grep -v supergpqa | tr '\n' ',' | sed 's/,$//')
  say "start saga_$part on GPU $g ($T)"
  env $TORCH FE_INCLUDE=$G/lm_tasks FE_FASTLL=1 FE_MAXBS=64 CUDA_VISIBLE_DEVICES=$g nice -n 5 $PY $D/flag_eval.py $D/ckpt/saga_x24q.f16.pt $D/saga_kf7b65.json $O/saga_$part.json $T 0 auto > $O/saga_$part.log 2>&1
  say "saga_$part rc=$? $(grep FLAGEVAL $O/saga_$part.log | tr '\n' ' ' | cut -c1-1200)"
done
rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null; say "SAGA_SPLIT_DONE (GPU $g released)"
