#!/bin/bash
# after R13 SFT+eval: R14 teacher data (multilingual, knowledge, natural stop) + verified IF answers for the 60k constraint prompts
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
until grep -q "R13_DONE" /workspace/saga_loop/LOG.md; do sleep 60; done
until [ -s $L/data/big/if_prompts_60k.jsonl ]; do sleep 60; done
while pgrep -f "saga_loop/code/ev|lc_train.py" >/dev/null; do sleep 30; done
logmd "R14_GEN_START"
[ -s $L/data/big/r14_sft.jsonl ] || retry $PY_VLLM $L/code/r14_data.py $L/data/big/r14_sft.jsonl > $L/logs/r14_data.log 2>&1
logmd "R14_DATA $(grep R14_DATA $L/logs/r14_data.log | tail -1 | cut -c1-300)"
[ -s $L/data/big/if_verified.jsonl ] || retry $PY_VLLM $L/code/r14_if.py $L/data/big/if_prompts_60k.jsonl $L/data/big/if_verified.jsonl > $L/logs/r14_if.log 2>&1
logmd "R14_IF $(grep R14_IF $L/logs/r14_if.log | tail -1)"
logmd "R14_GEN_DONE"
