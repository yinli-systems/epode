#!/bin/bash
# tokenizer workstream: LM-proxy runs on the new pod, one tokenizer per GPU, always inside the shared GPU lock.
# usage: run_lm_proxy.sh <nameA> [nameB]   (A on GPU0, B on GPU1, both inside one lock hold)
cd /opt/pretrain_next/tokenizer
export TORCHINDUCTOR_CACHE_DIR=/opt/pretrain_next/tokenizer/cache/inductor TRITON_CACHE_DIR=/opt/pretrain_next/tokenizer/cache/triton
PY=/opt/sp-ml/bin/python
flock /opt/pretrain_next/.gpu_lock bash -c "
  echo \"[tokenizer workstream] lm_proxy $* start \$(date -u)\"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  CUDA_VISIBLE_DEVICES=0 taskset -c 64-95,192-223 $PY scripts/lm_proxy.py $1 > logs/lm_proxy_$1.log 2>&1 &
  ${2:+CUDA_VISIBLE_DEVICES=1 taskset -c 96-127,224-255 $PY scripts/lm_proxy.py $2 > logs/lm_proxy_$2.log 2>&1 &}
  wait; echo \"[tokenizer workstream] lm_proxy $* end \$(date -u)\""
