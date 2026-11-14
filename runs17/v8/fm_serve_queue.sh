#!/bin/bash
# Eval pod (2026-11-14): after job 5, the serving benchmarks one locked job at a time (each through fm_lockrun.sh, so our
# checkpoint evals and other jobs can run in between): our server (job 6), then vLLM for each public model (job 7).
# usage: fm_serve_queue.sh <pid to wait for>
cd /opt/t18/fm
while kill -0 $1 2>/dev/null; do sleep 5; done
bash lockrun.sh /opt/t18/fm/r6.log /opt/t18/fm/port5/fm_job6.sh
for mt in allenai/OLMoE-1B-7B-0125:vllm_olmoe_1b7b Qwen/Qwen2.5-1.5B:vllm_qwen25_1p5b NousResearch/Llama-2-7b-hf:vllm_llama2_7b; do
  bash lockrun.sh /opt/t18/fm/r7_${mt#*:}.log /opt/t18/fm/port5/fm_job7_vllm.sh ${mt%%:*} ${mt#*:}
done
echo "$(date -u +%T) SERVE_QUEUE done"
