#!/bin/bash
# Competitors through the held-out suite (runs17/heldout17.sh hf ...), one after another on a free GPU (pod N after the
# architecture proxies). Results: runs17/heldout/<model>/<task>.json. Weights come from the HF hub into HF_HOME.
# usage: heldout_comp_queue.sh [groups] [LIMIT]        e.g. heldout_comp_queue.sh heldout,code none
R=/opt/keyframe-v12-20261106; cd $R; export HF_HOME=/opt/hf17 HF_HUB_ENABLE_HF_TRANSFER=1
GRPS=${1:-heldout,code,genqa,mc}; LIMIT=${2:-none}
MODELS="Qwen/Qwen3-8B-Base allenai/OLMoE-1B-7B-0125 ibm-granite/granite-4.0-h-tiny-base allenai/Olmo-3-1025-7B Qwen/Qwen3-4B-Base
HuggingFaceTB/SmolLM3-3B-Base ibm-granite/granite-3.1-3b-a800m-base moonshotai/Moonlight-16B-A3B Qwen/Qwen3-30B-A3B-Base"
for M in $MODELS; do
  name=$(echo $M | tr '/' '_'); OUT=runs17/heldout/$name
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -u +%T) GPU busy, waiting"; until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done; }
  echo "$(date -u +%T) COMP_START $M"
  bash runs17/heldout17.sh hf $M $OUT $GRPS $LIMIT 2>&1 | grep -E "^HELDOUT|^skip" | cut -c1-300
  echo "$(date -u +%T) COMP_END $M"
done
echo "$(date -u +%T) COMP_QUEUE_DONE"
