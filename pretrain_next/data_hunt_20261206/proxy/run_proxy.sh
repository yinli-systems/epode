#!/bin/bash
# run_proxy.sh: SYNTH proxy A/B, arms A then SYNTH
# (proxy_train.py), each on ONE claimed GPU (GPU 1 shared with the other project's idle placeholder,
# run as EVAL_GPUS=1 FORCE_GPUS=1 CORE_YIELD=0; their processes untouched) (reserved first, else a free one of EVAL_GPUS), claimed only while no per-1000-step core eval
# phase is live (core_wait/<S>; core evals go first). Waits for the K4b SYNTH rows. Results /opt/flag_eval/data_hunt/proxy/<arm>/result.json.
set -u; D=/opt/flag_eval; P=$D/data_hunt; L=$P/proxy/run.log; mkdir -p $P/proxy
PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}; FORCE_GPUS=${FORCE_GPUS:-2}
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR=/opt/cache/triton \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say(){ echo "$(date -u +%T) $*" >> $L; }
core_live(){ local f p; for f in $D/core_wait/*; do [ -e "$f" ] || continue; p=$(cat "$f" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
claim(){ while :; do [ "${CORE_YIELD:-1}" = 1 ] && core_live && { sleep 10; continue; }; [ "${USE_RESERVE:-1}" = 1 ] && g=$(take_reserved) && [ -n "$g" ] && { echo $g; return; }
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " -v F=" $FORCE_GPUS " '($2 < 1024 || (index(F, " " $1 " ") && $2 < 4096)) && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done; sleep 5; done; }
[ -n "${WAIT_PID:-}" ] && { while kill -0 $WAIT_PID 2>/dev/null; do sleep 20; done; rmdir $D/gpu_lock/1 2>/dev/null; say "previous arm (PID $WAIT_PID) finished, GPU 1 lock released"; }
for arm in ${ARMS:-A RCQA SYNTH}; do
  [ -s $P/proxy/$arm/result.json ] && { say "$arm done before"; continue; }
  [ $arm = SYNTH ] && { until grep -q K4_BUILD_DONE $P/k4b_build.log 2>/dev/null; do sleep 30; done; say "K4b ready: $(grep K4_BUILD_DONE $P/k4b_build.log)"; }   # arm A needs no SYNTH rows
  g=$(claim); say "$arm on GPU $g"
  case $arm in RCQA) SR=$P/RCQA/rows.u16; FR=25;; RCQA5T) SR=$P/RCQA2/rows.u16; FR=5;; RCQA5) SR=$P/RCQA/rows.u16; FR=5;; RCQA5YN) SR=$P/RCQA3/rows.u16; FR=5;; A2) SR=$P/NULL/rows.u16; FR=5;; QFORM5) SR=$P/QFORM/rows.u16; FR=5;; QF2) SR=$P/QFORM_V2/rows.u16; FR=5;; QF2RC) SR=$P/QF2RC/rows.u16; FR=5;; QF3) SR=$P/QFORM_V3/rows.u16; FR=5;; RCQA1) SR=$P/RCQA/rows.u16; FR=1;; MATHB) SR=$P/MATHB/rows.u16; FR=5;; MATHB2) SR=$P/MATHB2/rows.u16; FR=5;; QFORM5HO) SR=$P/QFORM_HO/rows.u16; FR=5;; A3) SR=$P/NULL2/rows.u16; FR=5;; *) SR=$P/K4b/rows.u16; FR=25;; esac   # RCQA5T: 4 templates, 5%   # 12-06 05:15: arm RCQA = Dolmino wiki_to_rcqa (passed the manual audit)
  [ $arm = RCQA5YN ] && { until grep -q RCQA_BUILD_DONE $P/rcqa3_build.log 2>/dev/null; do sleep 30; done; say "RCQA3 rows ready"; }
  [ $arm = RCQA5T ] && { until grep -q RCQA_BUILD_DONE $P/rcqa2_build.log 2>/dev/null; do sleep 30; done; say "RCQA2 rows ready"; }
  case $arm in MATHB|MATHB2) until [ -s $P/$arm/CARD.json ]; do sleep 30; done; say "$arm rows ready";; esac   # 12-06 20:05 math batch
  case $arm in QF3) until [ -s $P/QFORM_V3/CARD.json ]; do sleep 30; done; say "QF3 rows ready";; esac
  case $arm in QF2) until [ -s $P/QFORM_V2/CARD.json ]; do sleep 30; done; say "QF2 rows ready";; QF2RC) until [ -s $P/QF2RC/CARD.json ]; do sleep 30; done; say "QF2RC rows ready";; esac
  case $arm in QFORM5*) d=$(dirname ${SR:-x}); until grep -q QFORM_ROWS_DONE $P/qform/rows_$arm.log 2>/dev/null; do sleep 30; done; say "$arm rows ready";; esac   # 12-06 14:00 qform multi-format set
  [ $arm = RCQA ] && { until grep -q RCQA_BUILD_DONE $P/rcqa_build.log 2>/dev/null; do sleep 30; done; say "RCQA rows ready"; }
  t0=$(date +%s); FRAC=$FR SYN_ROWS=$SR CUDA_VISIBLE_DEVICES=$g nice -n 5 $PY $P/proxy_train.py $arm $P/proxy/$arm > $P/proxy/$arm.out 2>&1
  say "$arm rc=$? $(( $(date +%s) - t0 )) s"
  rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null
done
say PROXY_ALL_DONE
