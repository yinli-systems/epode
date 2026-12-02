#!/bin/bash
# DROP 3-shot (own harness) on public 7-9B base models. Per model: download -> eval -> delete
# (disk is tight). Two lanes (GPU0/GPU1). Caches on /opt; downloads to /opt/tmp/peers (never /workspace).
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets HF_HUB_ENABLE_HF_TRANSFER=0
B=/opt/pretrain_next/evalsci/nlu_bench; PY=/opt/omni-tide-20261102/.venv/bin/python; L=$B/drop3_peers.log; R=$B/results/drop3own; D=/opt/tmp/peers
mkdir -p $R $D
one(){ gpu=$1; repo=$2; attn=$3; n=$(echo $repo | tr '/' '_'); d=$D/$n
  echo "$(date -u +%T) dl $repo" >> $L
  $PY -c "from huggingface_hub import snapshot_download as s; s('$repo', local_dir='$d', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.py','*.tiktoken'], ignore_patterns=['consolidated*','original/*'])" > $B/logs/dl_$n.log 2>&1
  CUDA_VISIBLE_DEVICES=$gpu $PY $B/drop3_own.py $n $d $R/$n.json --n 500 ${attn:+--attn $attn} > $B/logs/drop3own_$n.log 2>&1
  echo "$(date -u +%T) rc=$? $n $(grep DROP3 $B/logs/drop3own_$n.log | cut -c1-100)" >> $L
  rm -rf "$d"; echo "$(date -u +%T) deleted download $d" >> $L; }
( one 0 meta-llama/Meta-Llama-3.1-8B; one 0 mistralai/Mistral-7B-v0.3; one 0 allenai/OLMo-2-1124-7B ) &
( one 1 Qwen/Qwen3-8B-Base; one 1 meta-llama/Llama-2-7b-hf; one 1 google/gemma-2-9b eager ) &
wait; echo PEERS_DONE >> $L
