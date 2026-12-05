#!/bin/bash
# emo_requeue8.sh (peer-eval pod; 2026-12-05 ~22:36 Dubai): Emo_1b14b_1T and StdMoE_1b14b_1T engines failed KV profiling (their BPB
# ran). Requeue their 23 groups with the fixed-KV run_one_vn_tf.sh, on the EMO lock, need 50 GB (>= 12 GB stays free for Ling-mini HF).
cd /opt/peer_eval; export GATE_LOCK=/opt/peer_eval/hf_start_emo.lock
for m in allenai__Emo_1b14b_1T allenai__StdMoE_1b14b_1T; do
  echo "$(date -u +%T) requeue $m groups (fixed 6 GiB KV, need 50 GB, own lock)" >> logs/ckpt_series.log
  GPU_UTIL=0.14 setsid nohup bash gated_run.sh 50 $m logs/run_vn_$m.log bash run_one_vn_tf.sh peer_$m models/$m results/$m all > /dev/null 2>&1 < /dev/null & sleep 2
done
