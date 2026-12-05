#!/bin/bash
# run_ueval_flag.sh STEP [STEP ...]  (EVAL pod; 2026-12-05): UEval v1 (68 scored cells + 68 blind controls) on flagship checkpoints,
# with the same model build, tokenizer, FastHFLM log-likelihoods and cache env as run_step_eval.sh. GPU: takes the GPU that
# reserve_gpu.sh holds for us (same protocol as run_step_eval.sh: atomic mkdir reserve/take_G, stop the reserve holder = our own
# gpu_hold process, exact PID from G.hold), keeps it held with our own gpu_hold while it works, and gives it back at the end (the
# daemon then reserves the next free GPU). Exits if no reserved GPU is there. Starts no checkpoint after NO_START_AFTER (UTC HH:MM,
# default 14:25 = 18:25 Dubai) so the 11000-step eval finds its GPU.
set -u; D=/opt/flag_eval; U=$D/ueval_v1; R=$U/results; mkdir -p $R
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MODEL_DIR=$D/model_np2 EPODE_MOE_GROUPED=0 EPODE_MOE_TGROUPED=1 EPODE_FUSED_PREFILL=1 EPODE_FUSED_STEP=1 EPODE_MOE_FUSED=1 EPODE_FAST_GEN=1 \
  LL_MAXBS=64 FE_FASTLL=1
PY=/opt/omni-tide-20261102/.venv/bin/python; CFG=$D/full_C.json; NSA=${NO_START_AFTER:-14:25}
say(){ echo "$(date -u +%T) $*" >> $R/run.log; }
g=""
for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; c=$(basename $f .hold)
  mkdir $D/reserve/take_$c 2>/dev/null || continue
  hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; g=$c; break; done
[ -z "$g" ] && { say "no reserved GPU free, nothing run"; exit 1; }
CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $$ 0.9 >> $R/hold.log 2>&1 & myhold=$!
say "took reserved GPU $g (hold pid $myhold)"
for st in "$@"; do
  [ "$(date -u +%H:%M)" \> "$NSA" ] && { say "past $NSA, not starting step $st"; break; }
  S=$(printf %07d $st); C=$D/ckpt/step_$S.pt; [ -f $C ] || { say "no $C"; continue; }
  [ -s $R/ueval_step$S.json ] && { say "step $st done before, skipped"; continue; }
  t0=$(date +%s)   # our hold stays on the GPU during the run too (as in run_step_eval.sh), so the gap before the model loads is covered
  rm -f $R/items_step$S.jsonl
  UEVAL_LOG=$R/items_step$S.jsonl FE_INCLUDE=$U/lm_tasks FE_MAXBS=64 CUDA_VISIBLE_DEVICES=$g nice -n 5 $PY $D/flag_eval.py $C $CFG $R/ueval_step$S.json ueval,ueval_blind 0 auto \
    > $R/ueval_step$S.log 2>&1
  rc=$?
  say "step $st rc=$rc $(( $(date +%s) - t0 )) s"
done
kill $myhold 2>/dev/null; wait $myhold 2>/dev/null
rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null; say "released GPU $g"
