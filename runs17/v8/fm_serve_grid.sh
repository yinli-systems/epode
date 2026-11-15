#!/bin/bash
# Serving boundary grid (2026-11-15), same client as fm_serve_bench.sh (vllm bench serve, random prompts of fixed length,
# ignore_eos, temperature 0): input 128 / 1,024 / 3,072 tokens x output 32 / 512 x concurrency 1 / 16 / 64 (max 3,584
# tokens per request: fits every server's 4,096 context), num-prompts = max(8, 4 x concurrency); REPEAT (default 1).
# usage: fm_serve_grid.sh <tag> <port> <model name served> <tokenizer>   -> /opt/t18/fm/serve/<tag>/g_*.json
TAG=$1; PORT=$2; MODEL=$3; TOK=$4; O=/opt/t18/fm/serve/$TAG; mkdir -p $O
V=/opt/vllm-venv/bin/vllm
export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for rep in $(seq 1 ${REPEAT:-1}); do
for I in 128 1024 3072; do for OUT in 32 512; do for C in 1 16 64; do
  n=$(( C * 4 > 8 ? C * 4 : 8 )); name=g_i${I}_o${OUT}_c${C}_r$rep
  timeout 900 $V bench serve --backend openai --base-url http://127.0.0.1:$PORT --endpoint /v1/completions --model $MODEL \
    --tokenizer $TOK --dataset-name random --random-range-ratio 0 --random-input-len $I --random-output-len $OUT --ignore-eos \
    --temperature 0 --seed 0 --num-warmups 2 --num-prompts $n --max-concurrency $C --request-rate inf \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 --save-result --result-dir $O --result-filename $name.json \
    --label $TAG > $O/$name.log 2>&1
  echo "$(date -u +%T) GRID $TAG $name rc=$? $(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(json.dumps({k: round(d[k], 2) for k in ('completed', 'failed', 'output_throughput', 'median_ttft_ms', 'p95_ttft_ms', 'median_tpot_ms', 'p95_itl_ms') if k in d}))" $O/$name.json 2>&1 | tail -1)"
done; done; done; done
echo "$(date -u +%T) GRID $TAG done"
