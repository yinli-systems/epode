#!/bin/bash
# vn_probe_all.sh (peer-eval pod; 2026-12-05 19:50 Dubai): for each model vLLM 0.34 could not run, the HF reference log-probs, then
# vLLM nightly native, then vLLM nightly's Transformers backend; one engine at a time. Log: logs/vn_probe.log (PROBE lines + errors).
cd /opt/peer_eval && source env.sh
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 GPU_UTIL=0.16
L=logs/vn_probe.log
for m in inclusionAI__Ling-mini-base-2.0 amd__Instella-MoE-16B-A3B-Base allenai__Emo_1b14b_1T jetmoe__jetmoe-8b xverse__XVERSE-MoE-A4.2B; do
  echo "== $m $(date -u +%T)" >> $L
  timeout 900 venv_hf/bin/python staging_1315/vn_probe.py hf models/$m > logs/vn_probe_${m}_hf.log 2>&1; echo "hf rc=$? $(grep PROBE logs/vn_probe_${m}_hf.log) $(grep -E "Error" logs/vn_probe_${m}_hf.log | tail -1 | cut -c1-200)" >> $L
  for impl in auto transformers; do
    VLLM_EXTRA='{"moe_backend": "triton"}' timeout 1200 venv_vn/bin/python staging_1315/vn_probe.py vllm models/$m $impl > logs/vn_probe_${m}_$impl.log 2>&1
    echo "vllm-$impl rc=$? $(grep PROBE logs/vn_probe_${m}_$impl.log) $(grep -E "Error" logs/vn_probe_${m}_$impl.log | tail -1 | cut -c1-200)" >> $L
    grep -q PROBE logs/vn_probe_${m}_$impl.log && break
  done
done
echo "PROBE_ALL_DONE $(date -u +%T)" >> $L
