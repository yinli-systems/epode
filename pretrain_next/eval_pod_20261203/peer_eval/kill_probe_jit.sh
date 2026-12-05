#!/bin/bash
# kill_probe_jit.sh (peer-eval pod; 2026-12-05 ~21:47 Dubai): the EMO vLLM probe picked FlashInfer fused MoE and started its sm_103
# JIT build (15+ min on this pod). Stop that probe (its python, EngineCore and their build children), exact PIDs, logged; rerun with Triton.
cd /opt/peer_eval
desc(){ for c in $(cat /proc/$1/task/*/children 2>/dev/null); do echo $c; desc $c; done; }
main=$(ps -eo pid,args | awk '/staging_1315\/vn_probe.py vllm models\/allenai__Emo_1b14b_1T transformers/ && !/awk/ {print $1}')
for p in $main; do
  for q in $(desc $p | sort -rn) $p; do c=$(tr "\0" " " < /proc/$q/cmdline 2>/dev/null | cut -c1-160); [ -n "$c" ] || continue
    kill $q 2>/dev/null && echo "$(date -u +%FT%TZ) kill $q (EMO vLLM probe stuck in FlashInfer JIT; rerun with Triton MoE): $c" >> KILL_LOG.txt && echo "killed $q $c"; done
done
