#!/bin/bash
# speedup_switch.sh (peer-eval pod; 2026-12-05 20:05 Dubai): stop HF queue v2 (2 lanes, batch cap 32), restart the vLLM scheduler with
# BUDGET=25 so the slow HF models get the GPU memory (running vLLM models finish normally; new vLLM launches wait), then start HF queue v3.
L=/opt/peer_eval/KILL_LOG.txt; cd /opt/peer_eval
for p in 1281268 1281270; do c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null); case "$c" in "bash run_hf_queue2.sh "*) kill $p && echo "$(date -u +%FT%TZ) stopped HF queue v2 lane $p ($c)" >> $L;; *) echo "skip $p '$c'";; esac; done
for p in 1281278 1281279; do c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null); case "$c" in *run_model_hf.py*) kill $p && echo "$(date -u +%FT%TZ) stopped HF v2 run $p ($(echo $c | cut -c1-80)) - restarts in v3" >> $L;; *) echo "skip $p '$c'";; esac; done
sleep 8; rm -f run_share/inclusionAI__Ling-mini-base-2.0 run_share/amd__Instella-MoE-16B-A3B-Base
BUDGET=25 bash staging_1315/restart_sched.sh 1089361
for lane in a b c; do (setsid nohup bash run_hf_queue3.sh $lane > /dev/null 2>&1 < /dev/null &); sleep 2; done
echo switched
