#!/bin/bash
# audit10_judge_rerun.sh: judge + report only, DeepGEMM off (first judge run hit "Corrupted JIT cache directory"), Triton attention (FA CuTe path: cutlass has no ThrMma). From audit10_run.sh: 10-dimension data-quality audit on the data pod, GPU1 only, read-only on reels.
# sample (objective metrics + e5 coherence) -> judge (Qwen3-30B-A3B-Instruct-2507 FP8, vLLM) -> report. Log: audit10_20261202.out
set -u
cd /opt/pretrain_next/checks
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home/hub HF_DATASETS_CACHE=/opt/hf_home/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  VLLM_USE_DEEP_GEMM=0 DG_JIT_CACHE_DIR=/opt/cache/deepgemm VLLM_ATTENTION_BACKEND=TRITON_ATTN VLLM_CACHE_ROOT=/opt/cache/vllm TORCHINDUCTOR_CACHE_DIR=/opt/cache/inductor HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=1
mkdir -p /opt/cache/triton /opt/cache/vllm /opt/cache/inductor /opt/tmp
: # sample stage already done (audit10_obj.json, audit10_sample.jsonl)
echo "$(date -u +%T) judge start"
nice -n 5 /opt/vllm-venv/bin/python audit10_20261202.py judge || { echo "$(date -u +%T) JUDGE_FAIL"; exit 1; }
nice -n 5 /opt/omni-tide-20261102/.venv/bin/python audit10_20261202.py report
echo "$(date -u +%T) AUDIT10_ALL_DONE"
