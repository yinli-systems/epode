#!/bin/bash
# Serving benchmark matrix, identical for every engine (2026-11-14): vLLM's own client (vllm bench serve, /opt/vllm-venv),
# OpenAI completions with streaming, random prompts of fixed token length in each model's own tokenizer, ignore_eos,
# temperature 0. Workloads: 512 in / 128 out at concurrency 1 / 4 / 16 / 64; Poisson arrivals at 4 and 16 req/s (cap 64);
# long context 3,584 in / 256 out at concurrency 1 and 8 (fits the 4,096 context of every model). Metrics: TTFT, TPOT, ITL, E2E at p50 / p95 / p99, throughput.
# usage: fm_serve_bench.sh <tag> <port> <model name served> <tokenizer path or HF id>   -> /opt/t18/fm/serve/<tag>/*.json
TAG=$1; PORT=$2; MODEL=$3; TOK=$4; O=/opt/t18/fm/serve/$TAG; mkdir -p $O
V=/opt/vllm-venv/bin/vllm
export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
run() { for rep in $(seq 1 ${REPEAT:-1}); do run1 $1$([ ${REPEAT:-1} -gt 1 ] && echo _r$rep) "${@:2}"; done; }
run1() { name=$1; shift
  [ -n "$SUBSET" ] && ! echo " $SUBSET " | grep -q " ${name%_r*} " && return      # SUBSET="c1 c64 ..." runs only those
  curl -sf "127.0.0.1:$PORT/stats?reset=1" > /dev/null 2>&1                 # our server: server-side queue / TTFT stats
  timeout 900 $V bench serve --backend openai --base-url http://127.0.0.1:$PORT --endpoint /v1/completions --model $MODEL \
    --tokenizer $TOK --dataset-name random --random-range-ratio 0 --ignore-eos --temperature 0 --seed 0 --num-warmups 2 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 --save-result --result-dir $O --result-filename $name.json \
    --label $TAG $([ -n "$GOODPUT" ] && echo --goodput $GOODPUT) "$@" > $O/$name.log 2>&1
  echo "$(date -u +%T) SERVE $TAG $name rc=$? $(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(json.dumps({k: round(d[k], 2) for k in ('completed', 'failed', 'request_goodput', 'request_throughput', 'output_throughput', 'median_ttft_ms', 'p95_ttft_ms', 'p99_ttft_ms', 'median_tpot_ms', 'p95_tpot_ms', 'p99_tpot_ms', 'median_itl_ms', 'p95_itl_ms', 'p99_itl_ms', 'median_e2el_ms', 'p95_e2el_ms', 'p99_e2el_ms') if k in d}))" $O/$name.json 2>&1 | tail -1) $(curl -sf "127.0.0.1:$PORT/stats?reset=1" | tee $O/$name.stats.json 2>/dev/null)"
}
S="--random-input-len 512 --random-output-len 128"
run c1  $S --num-prompts 16  --max-concurrency 1  --request-rate inf
run c4  $S --num-prompts 32  --max-concurrency 4  --request-rate inf
run c16 $S --num-prompts 64  --max-concurrency 16 --request-rate inf
run c64 $S --num-prompts 256 --max-concurrency 64 --request-rate inf
run r4  $S --num-prompts 200 --max-concurrency 64 --request-rate 4
run r16 $S --num-prompts 200 --max-concurrency 64 --request-rate 16
L="--random-input-len 3584 --random-output-len 256"
run long1 $L --num-prompts 8  --max-concurrency 1 --request-rate inf
run long8 $L --num-prompts 32 --max-concurrency 8 --request-rate inf
echo "$(date -u +%T) SERVE $TAG done"
