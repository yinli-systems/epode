#!/bin/bash
# emo_requeue9.sh. Emo_1b14b_1T / StdMoE_1b14b_1T wait for 50 GB
# free, but the Ling-mini HF run now holds 191 GB (PyTorch cache), so after Preanneal ends only ~48 GB are free and the two would run one
# after the other. Fixed-KV EMO engines need ~37 GB; requeue both with need 44 (>= 7 GB margin; Ling's allocator releases its cached
# blocks before it would OOM). Cancels only the two waiting starts (nothing started). Exact PIDs, logged.
cd /opt/peer_eval
for spec in 1706259:allenai__Emo_1b14b_1T 1706265:allenai__StdMoE_1b14b_1T; do
  p=${spec%%:*}; m=${spec#*:}; c=$(tr "\0" " " < /proc/$p/cmdline 2>/dev/null)
  case "$c" in *"gated_run.sh 50 $m "*) kids=$(cat /proc/$p/task/*/children 2>/dev/null)
    for k in $kids; do ck=$(tr "\0" " " < /proc/$k/cmdline 2>/dev/null); case "$ck" in "flock 9 "|"sleep 30 ") ;; *) echo "ABORT: $p has child $k: $ck"; exit 1;; esac; done
    kill $p && echo "$(date -u +%FT%TZ) kill $p (EMO gated start waiting for 50 GB; requeued with need 44): $c" | cut -c1-260 >> KILL_LOG.txt && echo "killed $p"
    for k in $kids; do [ "$(tr "\0" " " < /proc/$k/cmdline 2>/dev/null)" = "flock 9 " ] && kill $k && echo "$(date -u +%FT%TZ) kill $k (its flock 9 child)" >> KILL_LOG.txt && echo "killed flock $k"; done;;
  *) echo "SKIP $p: $c";; esac
done
sleep 2; export GATE_LOCK=/opt/peer_eval/hf_start_emo.lock
for m in allenai__Emo_1b14b_1T allenai__StdMoE_1b14b_1T; do
  echo "$(date -u +%T) requeue $m groups (fixed 6 GiB KV, need 44 GB, own lock)" >> logs/ckpt_series.log
  GPU_UTIL=0.14 setsid nohup bash gated_run.sh 44 $m logs/run_vn_$m.log bash run_one_vn_tf.sh peer_$m models/$m results/$m all > /dev/null 2>&1 < /dev/null & sleep 2
done
