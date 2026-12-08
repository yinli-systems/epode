#!/bin/bash
# emo_switch5.sh (peer-eval pod; 2026-12-05 ~22:05 Dubai): at share 0.12 the EMO vLLM engine had no room left for KV cache (model
# 25.3 GiB + compile/graphs/warm-up; it also started together with kanana). Cancel the three EMO gated starts still waiting on the lock
# (nothing started), then requeue all four at share 0.14 / max_num_seqs 256 (Emo_1b14b_1T again for its 23 groups; its BPB is running).
cd /opt/peer_eval
for spec in 1642137:allenai__StdMoE_1b14b_1T_Preanneal 1642337:allenai__StdMoE_1b14b_1T 1642346:allenai__StdMoE_1b14b_130B; do
  p=${spec%%:*}; m=${spec#*:}; c=$(tr "\0" " " < /proc/$p/cmdline 2>/dev/null)
  case "$c" in *"gated_run.sh 36 $m "*) kids=$(cat /proc/$p/task/*/children 2>/dev/null)
    kill $p && echo "$(date -u +%FT%TZ) kill $p (EMO gated start at share 0.12, still waiting on lock; requeued at 0.14): $c" | cut -c1-260 >> KILL_LOG.txt && echo "killed $p"
    for k in $kids; do [ "$(tr "\0" " " < /proc/$k/cmdline 2>/dev/null)" = "flock 9 " ] && kill $k && echo "$(date -u +%FT%TZ) kill $k (its flock 9 child)" >> KILL_LOG.txt && echo "killed flock $k"; done;;
  *) echo "SKIP $p: $c";; esac
done
sleep 2
GPU_UTIL=0.14 NEED=39 bash emo_vllm_series.sh
