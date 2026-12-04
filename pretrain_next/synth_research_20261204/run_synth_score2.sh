#!/bin/bash
# run_synth_score.sh: synth_score.py on
# one claimed GPU (the reserved one first, else a free one of EVAL_GPUS; same lock rules as run_step_eval.sh). Results in synth_research/.
set -u; D=/opt/flag_eval; O=$D/synth_research; L=$O/score.log
PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}; FORCE_GPUS=${FORCE_GPUS:-2}
export SRC_GLOB=/opt/flag_eval/synth_research/samples2_split/*.jsonl HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home TRITON_CACHE_DIR=/opt/cache/triton \
  HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
say(){ echo "$(date -u +%T) $*" >> $L; }
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
claim(){ while :; do g=$(take_reserved); [ -n "$g" ] && { echo $g; return; }
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " -v F=" $FORCE_GPUS " '($2 < 1024 || (index(F, " " $1 " ") && $2 < 4096)) && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done; sleep 2; done; }
until grep -q SYNTH_SCORE_RUN_DONE $L 2>/dev/null; do sleep 20; done; g=$(claim); say "synth score pass 2 on GPU $g"
CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $$ 0.9 >> $O/hold.log 2>&1 & hp=$!
t0=$(date +%s); CUDA_VISIBLE_DEVICES=$g nice -n 5 $PY $O/synth_score.py $O/synth_scores2.json > $O/synth_score2.out 2>&1
say "rc=$? $(( $(date +%s) - t0 )) s"
kill $hp 2>/dev/null; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null; say "SYNTH_SCORE2_RUN_DONE (GPU $g released)"
