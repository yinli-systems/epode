#!/bin/bash
# run_saga_eval.sh (eval pod, A40; 2026-12-04 03:55 Dubai
Saga's final base soup x24q (kf7b65: d 2048, 24 layers, 44 experts top-4,
# ~150B tokens + anneal) on the tests the flagship gets but Saga never had: stop/repetition (stop_rep_test.py), the 120-question capability
# probe (capability_probe.py), CMMLU cloze 5-shot and MMLU cloze 5-shot (FastLL), all on ONE claimed A40 of EVAL_GPUS (same claim/hold/yield
# rules as run_step_eval.sh: free < 1 GiB, mkdir lock, gpu_hold 0.9 GiB, yield if a foreign process lands within 10 s). Never touches others' jobs.
set -u; D=/opt/flag_eval; O=$D/results/saga_x24q; mkdir -p $O $D/gpu_lock; L=$O/run.log; CK=$D/ckpt/saga_x24q.f16.pt; CFG=$D/saga_kf7b65.json
PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv \
  VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FE_FASTLL=1 \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
say(){ echo "$(date -u +%T) $*" >> $L; }
foreign_on(){ local u; u=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$1 '$1 == g {print $2}')
  nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$u -v k=$2 '$2 == u && $1 != k {print $1}'; }
claim(){ while :; do
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " '$2 < 1024 && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }
    done; sleep 2; done; }
until [ -s $CK ] && grep -q MD5_OK $D/results/saga_x24q_fetch.log 2>/dev/null; do sleep 10; done
say "waiting for a free GPU of [$EVAL_GPUS]"; wp=$$
while :; do g=$(claim)
  CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $wp 0.9 >> $O/hold.log 2>&1 & hp=$!
  sleep 10; [ -z "$(foreign_on $g $hp)" ] && break
  say "GPU $g also taken by another job, yield"; kill $hp; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g; sleep 5; done
say "claimed GPU $g"
run(){ local name=$1; shift; local t0=$(date +%s); CUDA_VISIBLE_DEVICES=$g "$@" > $O/$name.log 2>&1; say "$name rc=$? $(( $(date +%s) - t0 )) s"; }
run stop_rep env STOPREP_CFG=$CFG $PY $D/stop_rep_test.py $CK $O/stop_rep.json
run probe env PROBE_CFG=$CFG $PY $D/capability_probe.py $CK $O/probe.json $O/probe.md
run cmmlu_cloze5 env FE_INCLUDE=$D/lm_tasks FE_MAXBS=64 $PY $D/flag_eval.py $CK $CFG $O/cmmlu_cloze5.json cmmlu_cloze 5 auto
run mmlu_cloze5 env FE_MAXBS=64 $PY $D/flag_eval.py $CK $CFG $O/mmlu_cloze5.json mmlu_continuation 5 auto
kill $hp 2>/dev/null; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g; say "SAGA_EVAL_DONE (GPU $g released)"
