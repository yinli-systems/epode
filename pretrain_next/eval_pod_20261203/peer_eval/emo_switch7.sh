#!/bin/bash
# emo_switch7.sh (peer-eval pod; 2026-12-05 ~22:22 Dubai): the share-0.12 Preanneal run inherited fd 9 (start lock) from the gated_run
# that emo_switch5 killed before it released the lock, so the three queued EMO starts are stuck until Preanneal ends. gated_run.sh now
# closes fd 9 for its CMD and takes GATE_LOCK. Cancel the three stuck starts (nothing started) and requeue them on their own lock:
# Emo_1b14b_1T share 0.14 (need 39 GB); StdMoE_1T / StdMoE_130B share 0.12, need 50 GB, so >= 15 GB stays free for the Ling-mini HF run
cd /opt/peer_eval
for spec in 1649390:allenai__Emo_1b14b_1T 1649587:allenai__StdMoE_1b14b_1T 1649591:allenai__StdMoE_1b14b_130B; do
  p=${spec%%:*}; m=${spec#*:}; c=$(tr "\0" " " < /proc/$p/cmdline 2>/dev/null)
  case "$c" in *"gated_run.sh 39 $m "*) kids=$(cat /proc/$p/task/*/children 2>/dev/null)
    kill $p && echo "$(date -u +%FT%TZ) kill $p (EMO gated start stuck on a lock held by the orphaned Preanneal run; requeued on GATE_LOCK hf_start_emo.lock): $c" | cut -c1-300 >> KILL_LOG.txt && echo "killed $p"
    for k in $kids; do [ "$(tr "\0" " " < /proc/$k/cmdline 2>/dev/null)" = "flock 9 " ] && kill $k && echo "$(date -u +%FT%TZ) kill $k (its flock 9 child)" >> KILL_LOG.txt && echo "killed flock $k"; done;;
  *) echo "SKIP $p: $c";; esac
done
export GATE_LOCK=/opt/peer_eval/hf_start_emo.lock
q(){ m=$1; u=$2; need=$3; echo "$(date -u +%T) queue $m on vLLM nightly Transformers backend (share $u, need $need GB, own lock)" >> logs/ckpt_series.log
  GPU_UTIL=$u setsid nohup bash gated_run.sh $need $m logs/run_vn_$m.log bash run_one_vn_tf.sh peer_$m models/$m results/$m all > /dev/null 2>&1 < /dev/null & sleep 2; }
q allenai__Emo_1b14b_1T 0.14 39
q allenai__StdMoE_1b14b_1T 0.12 50
q allenai__StdMoE_1b14b_130B 0.12 50
