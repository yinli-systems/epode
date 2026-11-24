#!/bin/bash
# after final ranking: serving benchmark on the winner (GPU free), then RAG server smoke test.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT; VP=/opt/saga_chat/vplug:$CHAT:$HERE
until grep -q "RANKING_FINAL" /workspace/saga_loop/LOG.md; do sleep 30; done
W=$(head -1 $L/logs/best_final.txt | cut -d' ' -f1); logmd "FINAL_WINNER $W"
retry env PYTHONPATH=$VP $PY_VLLM $L/code/bench_serve.py $L/hfx/$W $L/eval/$W/bench_serve.json > $L/logs/bench_serve.log 2>&1
logmd "BENCH $(tail -1 $L/logs/bench_serve.log | cut -c1-500)"
env PYTHONPATH=$VP $PY_VLLM $L/code/rag_serve.py $L/hfx/$W --port 8300 --util 0.25 > $L/logs/rag_serve.log 2>&1 &
SP=$!; for i in $(seq 1 60); do curl -s -m 2 localhost:8300 >/dev/null 2>&1 && break; sleep 10; done
for Q in "Who wrote the novel One Hundred Years of Solitude?" "埃菲尔铁塔有多高？" "What is the capital of Australia?"; do
  R=$(curl -s -m 120 localhost:8300/v1/chat/completions -H 'Content-Type: application/json' -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$Q\"}],\"rag\":true,\"temperature\":0}")
  logmd "RAG_SERVE_TEST Q=$Q A=$(echo "$R" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["choices"][0]["message"]["content"][:200].replace(chr(10)," "), "| src:", d["sources"][0]["url"][:80])' 2>&1)"
done
kill $SP; logmd "FINAL_DRIVER_DONE"
