#!/bin/bash
# Public base models of the same sizes on the 50 everyday prompts (same decoding as our models).
cd /opt/eval1b; PY=/opt/剪辑小模型/venv/bin/剪辑小模型; O=/opt/eval1b/everyday50/public; mkdir -p $O
export HF_HOME=/opt/剪辑小模型/hf HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=0
while read repo name; do
  [ -z "$repo" ] && continue; f=$O/$(echo $repo | tr '/' '_').jsonl
  [ -s $f ] && [ $(wc -l < $f) = 50 ] && continue
  for try in 1 2 3; do
    $PY -c "from huggingface_hub import snapshot_download as s; s('$repo', allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.py','*.tiktoken'])" >> $O/download.log 2>&1 && break
    echo "$(date -u +%T) download retry $try $repo" >> $O/run.log; sleep 60
  done
  $PY /opt/eval1b/hf_gen50.py $repo "$name" /opt/eval1b/prompts50.json $f >> $O/run.log 2>&1 || echo "$(date -u +%T) FAILED $repo" >> $O/run.log
done <<LIST
Qwen/Qwen3-0.6B-Base Qwen3-0.6B-Base
Qwen/Qwen2.5-0.5B Qwen2.5-0.5B
HuggingFaceTB/SmolLM2-360M SmolLM2-360M
Qwen/Qwen3-1.7B-Base Qwen3-1.7B-Base
HuggingFaceTB/SmolLM2-1.7B SmolLM2-1.7B
allenai/OLMo-2-0425-1B OLMo-2-1B
ibm-granite/granite-3.0-1b-a400m-base Granite-3.0-1B-A400M (MoE)
ibm-granite/granite-3.1-3b-a800m-base Granite-3.1-3B-A800M (MoE)
Qwen/Qwen2.5-3B Qwen2.5-3B
HuggingFaceTB/SmolLM3-3B-Base SmolLM3-3B-Base
Qwen/Qwen3-4B-Base Qwen3-4B-Base
LIST
echo "$(date -u +%T) RUNHF50_DONE" >> $O/run.log
