#!/bin/bash
# test_mmlupro_units.sh (eval pod; 2026-12-04): smoke test of the MMLU-Pro configs (make_mmlupro_tasks.py) on step 7000 with
# FE_LIMIT=40 questions, letters and cloze, torch path (the regular eval setting). Waits for step 7000's EVAL_DONE, then the usual GPU
# claim (reserved first, else a free one of EVAL_GPUS, else GPU 2 under the FORCE rule).
set -u; D=/opt/flag_eval; O=$D/results/mmlupro_test; mkdir -p $O; L=$O/test.log; C=$D/ckpt/step_0007000.pt
PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}; FORCE_GPUS=${FORCE_GPUS:-2}
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FE_FASTLL=1 \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
say(){ echo "$(date -u +%T) $*" >> $L; }
until grep -q "EVAL_DONE step 0007000" $D/results/step_0007000/progress.log 2>/dev/null; do sleep 15; done
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
claim(){ while :; do g=$(take_reserved); [ -n "$g" ] && { echo $g; return; }
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " -v F=" $FORCE_GPUS " '($2 < 1024 || (index(F, " " $1 " ") && $2 < 4096)) && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done; sleep 2; done; }
g=$(claim); say "mmlu-pro smoke test on GPU $g"
CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $$ 0.9 >> $O/hold.log 2>&1 & hp=$!
for t in lmmlu_pro lmmlu_pro_cloze; do t0=$(date +%s)
  FE_LIMIT=40 FE_INCLUDE=$D/lm_tasks FE_MAXBS=64 CUDA_VISIBLE_DEVICES=$g $PY $D/flag_eval.py $C $D/full_C.json $O/$t.json $t 5 auto > $O/$t.log 2>&1
  say "$t rc=$? $(( $(date +%s) - t0 )) s $(grep "FLAGEVAL $t " $O/$t.log | cut -c1-200)"; done
kill $hp 2>/dev/null; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null; say "MMLUPRO_TEST_DONE (GPU $g released)"
