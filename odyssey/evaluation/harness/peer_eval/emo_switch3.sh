#!/bin/bash
# emo_switch3.sh (peer-eval pod; 2026-12-05 ~21:58 Dubai). vLLM nightly Transformers backend on EMO passed the numerics check
# (mean log-prob vs HF reference: en -1.7122/-1.7114, code -1.2021/-1.1893, zh -1.5763/-1.583) once the tokenizer loads tokenizer.json.
# Stop the two slow HF EMO runs (avg8 only ~40% / ~20% done after 50 / 35 min at 7-10 requests/s; vLLM redoes avg8 in minutes) and start
# emo_vllm_series.sh (4 EMO checkpoints, all 23 groups + BPB, in parallel). Exact PIDs, cmdline checked, logged.
cd /opt/peer_eval
chk(){ pid=$1; pat=$2; c=$(tr "\0" " " < /proc/$pid/cmdline 2>/dev/null); case "$c" in *"$pat"*) kill $pid && echo "$(date -u +%FT%TZ) kill $pid ($3): $c" | cut -c1-400 >> KILL_LOG.txt && echo "killed $pid";; *) echo "SKIP $pid cmdline mismatch: $c";; esac; }
chk 1487126 "run_model_hf.py peer_allenai__Emo_1b14b_1T" "EMO HF avg8 ~40% at 7-10 req/s; moved to vLLM (numerics checked)"
chk 1561815 "run_model_hf.py peer_allenai__StdMoE_1b14b_130B" "StdMoE-130B HF avg8 ~20% at 7-10 req/s; moved to vLLM"
sleep 20
GPU_UTIL=0.12 NEED=36 bash emo_vllm_series.sh
