#!/bin/bash
# mpe_watch.sh:
# per-1000-step MultiPL-E (HumanEval + MBPP in JavaScript / Java / C++). For every results/step_S whose extras phase logged EXTRA_DONE and
# that has no multipl_e/mpe_stepS.json yet: claim a free GPU of EVAL_GPUS with the same lock/memory rule as run_step_eval.sh (never while a
# core phase is live), run multipl_e_eval_v2.py with the A40 fast env, release. Results: multipl_e/mpe_step<S>.json, summary multipl_e/mpe.log.
D=/opt/flag_eval; M=$D/multipl_e; PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"1 2 4"}
source $M/a40_fast_env.sh; export HF_HOME=/opt/hf_home TOKENIZERS_PARALLELISM=false
say(){ echo "$(date -u +%T) $*" >> $M/mpe_watch.log; }
core_live(){ local f p; for f in $D/core_wait/*; do [ -e "$f" ] || continue; p=$(cat "$f" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
claim(){ local g; while :; do core_live && { sleep 30; continue; }
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " '$2 < 4096 && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done; sleep 30; done; }
while :; do
  for r in $(ls -d $D/results/step_0* 2>/dev/null); do
    S=${r##*/step_}; [ -s $M/mpe_step$S.json ] && continue
    grep -q EXTRA_DONE $r/extra/progress.log 2>/dev/null || continue
    [ -s $D/ckpt/step_$S.pt ] || continue
    g=$(claim); say "step $S on GPU $g"; t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$g $PY $M/multipl_e_eval_v2.py $D/ckpt/step_$S.pt $M/mpe_step$S.json > $M/mpe_step$S.log 2>&1
    rmdir $D/gpu_lock/$g 2>/dev/null; say "step $S rc=$? $(( $(date +%s) - t0 )) s $(grep MULTIPLE_DONE $M/mpe_step$S.log | cut -c1-200)"
  done
  sleep 120
done
