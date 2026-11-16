#!/bin/bash
# 19:0x: swap bench26w.sh -> bench26x.sh (bf16-size GPU sharing) at the next model boundary: wait for a new row, then
# stop bench26w and its children and start bench26x (rows already written are skipped; part results on disk are reused).
O=/opt/t18/bench26; n0=$(grep -c . $O/summary.jsonl)
until [ $(grep -c . $O/summary.jsonl) -gt $n0 ]; do sleep 10; done
pkill -f "bench26w.sh /opt"; sleep 1; pkill -f fulleval_hf26.py; pkill -f "lm_eval --model vllm"; pkill -f vllm_mc.py; sleep 5; pkill -f "VLLM::EngineCore"; sleep 3
echo "$(date -u +%T) BENCH26 switched to bench26x.sh (GPU sharing by bf16 size)" >> $O/run.log
cd $O && nohup bash $O/bench26x.sh $O/models26.txt >> $O/nohup.out 2>&1 < /dev/null &
sleep 2
