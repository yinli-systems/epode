#!/bin/bash
# run_mcq_probe.sh: mcq_fewshot_probe.py on flagship step 7000, then Saga x24q (own config)
# for the contrast (Saga's letter MMLU is 55). One claimed GPU (reserved first, else free of EVAL_GPUS, else GPU 2 under the FORCE rule),
# torch path (the regular eval setting). Waits for step 7000's EVAL_DONE. Results in results/mcq_probe/.
set -u; D=/opt/flag_eval; O=$D/results/mcq_probe; mkdir -p $O; L=$O/run.log
PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}; FORCE_GPUS=${FORCE_GPUS:-2}
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home TRITON_CACHE_DIR=/opt/cache/triton \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
say(){ echo "$(date -u +%T) $*" >> $L; }
until grep -q "EVAL_DONE step 0007000" $D/results/step_0007000/progress.log 2>/dev/null; do sleep 15; done
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
claim(){ while :; do g=$(take_reserved); [ -n "$g" ] && { echo $g; return; }
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " -v F=" $FORCE_GPUS " '($2 < 1024 || (index(F, " " $1 " ") && $2 < 4096)) && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done; sleep 2; done; }
g=$(claim); say "mcq probe on GPU $g"
CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $$ 0.9 >> $O/hold.log 2>&1 & hp=$!
for spec in "step7000 $D/ckpt/step_0007000.pt $D/full_C.json" "saga_x24q $D/ckpt/saga_x24q.f16.pt $D/saga_kf7b65.json"; do set -- $spec
  t0=$(date +%s); CUDA_VISIBLE_DEVICES=$g $PY $D/mcq_fewshot_probe.py $2 $3 $O/$1.json > $O/$1.log 2>&1
  say "$1 rc=$? $(( $(date +%s) - t0 )) s $(grep MCQPROBE $O/$1.log | cut -c1-900)"; done
kill $hp 2>/dev/null; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null; say "MCQ_PROBE_DONE (GPU $g released)"
