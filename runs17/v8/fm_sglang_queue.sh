#!/bin/bash
# Eval pod (2026-11-14): after the vLLM serving queue, SGLang for each public model, one locked job each (fm_lockrun.sh).
# usage: fm_sglang_queue.sh <pid to wait for>
cd /opt/t18/fm
while kill -0 $1 2>/dev/null; do sleep 5; done
for mt in allenai/OLMoE-1B-7B-0125:sglang_olmoe_1b7b Qwen/Qwen2.5-1.5B:sglang_qwen25_1p5b NousResearch/Llama-2-7b-hf:sglang_llama2_7b; do
  bash lockrun.sh /opt/t18/fm/r8_${mt#*:}.log /opt/t18/fm/port5/fm_job8_sglang.sh ${mt%%:*} ${mt#*:}
done
echo "$(date -u +%T) SGLANG_QUEUE done"
