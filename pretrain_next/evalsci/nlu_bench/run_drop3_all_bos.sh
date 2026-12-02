#!/bin/bash
# DROP 3-shot rerun of ALL models with BOS added per tokenizer (v1 omitted BOS: Gemma-2 collapsed to F1 9). Download->eval->delete for public models.
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets HF_HUB_ENABLE_HF_TRANSFER=0
B=/opt/pretrain_next/evalsci/nlu_bench; M=/opt/pretrain_next/evalsci/models; PY=/opt/omni-tide-20261102/.venv/bin/python; L=$B/drop3_bos.log; R=$B/results/drop3bos; D=/opt/tmp/peers
mkdir -p $R $D
run(){ gpu=$1; n=$2; p=$3; attn=$4
  CUDA_VISIBLE_DEVICES=$gpu $PY $B/drop3_own.py $n $p $R/$n.json --n 500 ${attn:+--attn $attn} > $B/logs/drop3bos_$n.log 2>&1
  echo "$(date -u +%T) rc=$? $n $(grep DROP3 $B/logs/drop3bos_$n.log | cut -c1-100)" >> $L; }
pub(){ gpu=$1; repo=$2; attn=$3; n=$(echo $repo | tr '/' '_'); d=$D/$n
  $PY -c "from huggingface_hub import snapshot_download as s; s('$repo', local_dir='$d', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.py','*.tiktoken'], ignore_patterns=['consolidated*','original/*'])" > $B/logs/dl_$n.log 2>&1
  run $gpu $n $d $attn; rm -rf "$d"; }
( run 0 saga7b_base $M/saga7b_base; pub 0 meta-llama/Meta-Llama-3.1-8B; pub 0 mistralai/Mistral-7B-v0.3; pub 0 allenai/OLMo-2-1124-7B; run 0 qwen25_1.5B $M/Qwen2.5-1.5B ) &
( pub 1 google/gemma-2-9b eager; pub 1 meta-llama/Llama-2-7b-hf; pub 1 Qwen/Qwen3-8B-Base; run 1 qwen25_7B $M/Qwen2.5-7B; run 1 qwen25_3B $M/Qwen2.5-3B ) &
wait; echo BOS_DONE >> $L
