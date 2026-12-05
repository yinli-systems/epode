#!/bin/bash
# run_hf_queue3.sh LANE: three lanes, larger HF batches
# (HF_MAXBS 96: generation was batch 28), and a serialized memory gate: under one lock a model waits until the GPU has its bf16 size +
# 24 GB free and keeps the lock until it has loaded (16:01Z: three lanes passed the gate together and XVERSE ran out of memory).
#   a: Ling-mini-2.0 (tf 4.57)   b: Instella-MoE (tf 5.26) -> JetMoE (tf 5.26)   c: XVERSE (tf 4.57) -> EMO (tf 4.57)
# Finished groups are skipped (run_model_hf.py). Log logs/run_hf_queue3.log
cd /opt/peer_eval && source env.sh
export HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 HF_MAXBS=${HF_MAXBS:-96}
L=logs/run_hf_queue3.log; OMNI=/opt/omni-tide-20261102/.venv/bin/python; VHF=/opt/peer_eval/venv_hf/bin/python
free_gb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }
run(){ local m=$1 py=$2 off=$3 need=$4 O=results/$1 t0 pid n0 rc
  mkdir -p $O; exec 9>/opt/peer_eval/hf_start.lock; flock 9
  while [ $(free_gb) -lt $need ]; do sleep 30; done
  t0=$(date +%s); echo 18 > run_share/$m; echo "$(date -u +%T) start $m ($py, free $(free_gb) GB)" >> $L
  n0=$(grep -c "^LOADED" logs/run_hf_$m.log 2>/dev/null); n0=${n0:-0}
  HF_HUB_OFFLINE=$off UEVAL_LOG=$O/ueval_items.jsonl $py run_model_hf.py peer_$m models/$m $O all >> logs/run_hf_$m.log 2>&1 & pid=$!
  for i in $(seq 1 120); do [ $(grep -c "^LOADED" logs/run_hf_$m.log) -gt $n0 ] && break; kill -0 $pid 2>/dev/null || break; sleep 5; done
  sleep 60; flock -u 9; exec 9>&-          # one more minute so its first batch has allocated before the next model checks memory
  wait $pid; rc=$?
  echo "$(date -u +%T) end $m rc=$rc $(( $(date +%s)-t0 ))s groups $(ls $O/*.json 2>/dev/null | grep -v bpb.json | wc -l)/23 failed $(grep -c GROUP_FAILED logs/run_hf_$m.log)" >> $L
  rm -f run_share/$m; }
case $1 in
  a) run inclusionAI__Ling-mini-base-2.0 $OMNI 1 58;;
  b) run amd__Instella-MoE-16B-A3B-Base $VHF 0 56; run jetmoe__jetmoe-8b $VHF 0 40;;
  c) run xverse__XVERSE-MoE-A4.2B $OMNI 1 76; run allenai__Emo_1b14b_1T $OMNI 1 52;;
esac
echo "$(date -u +%T) LANE_$1_DONE" >> $L
