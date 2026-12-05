#!/bin/bash
# vn_probe2.sh (peer-eval pod; 2026-12-05 19:55 Dubai): re-probe after the local fixes (Ling-mini: transformers-5 import + nightly MTP
# skip; EMO: OutputRecorder import + default RoPE; XVERSE: Metaspace prepend_scheme). Log logs/vn_probe2.log
cd /opt/peer_eval && source env.sh
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 GPU_UTIL=0.16
L=logs/vn_probe2.log
for m in inclusionAI__Ling-mini-base-2.0 allenai__Emo_1b14b_1T xverse__XVERSE-MoE-A4.2B; do
  echo "== $m $(date -u +%T)" >> $L
  timeout 900 venv_hf/bin/python staging_1315/vn_probe.py hf models/$m > logs/vn_probe2_${m}_hf.log 2>&1
  echo "hf rc=$? $(grep PROBE logs/vn_probe2_${m}_hf.log) $(grep -E "Error|Exception" logs/vn_probe2_${m}_hf.log | tail -1 | cut -c1-200)" >> $L
done
m=inclusionAI__Ling-mini-base-2.0
VLLM_EXTRA='{"moe_backend": "triton"}' timeout 1200 venv_vn/bin/python staging_1315/vn_probe.py vllm models/$m auto > logs/vn_probe2_${m}_auto.log 2>&1
echo "ling vllm-nightly-auto rc=$? $(grep PROBE logs/vn_probe2_${m}_auto.log) $(grep -E "Error" logs/vn_probe2_${m}_auto.log | tail -1 | cut -c1-200)" >> $L
echo "PROBE2_DONE $(date -u +%T)" >> $L
