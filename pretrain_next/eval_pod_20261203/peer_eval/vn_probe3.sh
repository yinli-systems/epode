#!/bin/bash
# vn_probe3.sh (peer-eval pod; 2026-12-05 20:00 Dubai): HF references with the older transformers 4.57 (the eval venv
# /opt/omni-tide-20261102/.venv already on this pod) for the remote-code models written for transformers 4.x. Log logs/vn_probe3.log
cd /opt/peer_eval && source env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
P=/opt/omni-tide-20261102/.venv/bin/python; L=logs/vn_probe3.log
for m in inclusionAI__Ling-mini-base-2.0 allenai__Emo_1b14b_1T xverse__XVERSE-MoE-A4.2B jetmoe__jetmoe-8b amd__Instella-MoE-16B-A3B-Base; do
  timeout 900 $P staging_1315/vn_probe.py hf models/$m > logs/vn_probe3_${m}.log 2>&1
  echo "$m tf4.57 rc=$? $(grep PROBE logs/vn_probe3_${m}.log) $(grep -E "Error|Exception" logs/vn_probe3_${m}.log | tail -1 | cut -c1-200)" >> $L
done
echo "PROBE3_DONE $(date -u +%T)" >> $L
