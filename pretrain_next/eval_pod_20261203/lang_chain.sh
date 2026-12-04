#!/bin/bash
# lang_chain.sh. BLiMP + LAMBADA (make_lang_tasks.py) through
# run_step_eval.sh (usual GPU claim / reserve / shards):
#   0 smoke test: FE_LIMIT=20 per leaf on step 6000, BLiMP and LAMBADA each with FastLL (FE_FASTLL=1) and stock lm-eval (FE_FASTLL=0),
#     on one claimed GPU; the scores of the two paths are logged side by side (they must agree; BLiMP has an empty context)
#   1 step 6000: lblimp0, lambada0
#   2 Saga x24q (own config): lblimp0, lambada0, after the Saga reasoning run that is using results/step_saga_x24q has finished
# One LANG line per model (summarize_lang.py) in results/LANG_SUMMARY.log.
set -u; D=/opt/flag_eval; L=$D/results/lang_chain.log; LS=$D/results/LANG_SUMMARY.log; PY=/opt/omni-tide-20261102/.venv/bin/python
EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}; FORCE_GPUS=${FORCE_GPUS:-2}; O=$D/results/lang_test; mkdir -p $O
say(){ echo "$(date -u +%T) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
claim(){ while :; do g=$(take_reserved); [ -n "$g" ] && { echo $g; return; }
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " -v F=" $FORCE_GPUS " '($2 < 1024 || (index(F, " " $1 " ") && $2 < 4096)) && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done; sleep 2; done; }
g=$(claim); say "lang smoke test on GPU $g"
CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $$ 0.9 >> $O/hold.log 2>&1 & hp=$!
ok=1
for spec in "lblimp 1" "lblimp 0" "llambada 1" "llambada 0"; do set -- $spec
  FE_FASTLL=$2 FE_LIMIT=20 FE_INCLUDE=$D/lm_tasks FE_MAXBS=64 CUDA_VISIBLE_DEVICES=$g $PY $D/flag_eval.py $D/ckpt/step_0006000.pt $D/full_C.json $O/$1_fast$2.json $1 0 auto > $O/$1_fast$2.log 2>&1
  rc=$?; [ $rc -eq 0 ] || ok=0; say "$1 FE_FASTLL=$2 rc=$rc $(grep "FLAGEVAL $1 " $O/$1_fast$2.log | cut -c1-200)"; done
kill $hp 2>/dev/null; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null
[ $ok = 1 ] || { say "LANG_CHAIN_ABORT smoke test failed"; exit 1; }
say "smoke ok; stage 1: step 6000 lblimp0,lambada0"
bash $D/run_step_eval.sh 6000 lblimp0,lambada0 > $D/results/lang_stage1.out 2>&1
$PY $D/summarize_lang.py $D/results/step_0006000 step6000 >> $LS 2>&1; say "stage 1 done: $(tail -1 $LS | cut -c1-300)"
until grep -q "EVAL_DONE step saga_x24q" $D/results/step_saga_x24q/progress.log 2>/dev/null; do sleep 20; done
say "stage 2: Saga x24q lblimp0,lambada0"
CKPT=$D/ckpt/saga_x24q.f16.pt EVAL_CFG=$D/saga_kf7b65.json bash $D/run_step_eval.sh saga_x24q lblimp0,lambada0 > $D/results/lang_stage2.out 2>&1
$PY $D/summarize_lang.py $D/results/step_saga_x24q saga_x24q >> $LS 2>&1; say "stage 2 done: $(tail -1 $LS | cut -c1-300)"
say "LANG_CHAIN_DONE"
