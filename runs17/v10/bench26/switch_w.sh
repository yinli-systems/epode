#!/bin/bash
# 16:00: swap bench26v.sh -> bench26w.sh (MMLU / MMLU-Pro through vllm_mc.py once vmc_ok) between models, and replace
# the first vllm_mc control (vmc_control.sh) by vmc_control2.sh (writes vmc_ok when it passes).
O=/opt/t18/bench26
pkill -f "vmc_control.sh"
until grep "Llama-2-7b-hf" $O/summary.jsonl | grep -q '"mmlu_5shot": [0-9]'; do sleep 15; done
pkill -f "bench26v.sh /opt"; sleep 1; pkill -f fulleval_hf26.py; pkill -f "lm_eval --model vllm"; sleep 5; pkill -f "VLLM::EngineCore"; sleep 3
echo "$(date -u +%T) BENCH26 switched to bench26w.sh (vLLM MMLU/MMLU-Pro scorer after its control)" >> $O/run.log
cd $O && nohup bash $O/bench26w.sh $O/models26.txt >> $O/nohup.out 2>&1 < /dev/null &
nohup bash $O/vmc_control2.sh > $O/vmc_control2.out 2>&1 < /dev/null &
sleep 2
