#!/bin/bash
# Eval pod (2026-11-14): one public model served by vLLM (/opt/vllm-venv, bf16, no prefix cache, max 64 sequences like our
# server, max-model-len 4096, gpu-memory-utilization 0.85, vLLM's defaults otherwise: CUDA graphs, chunked prefill), then the
# serving matrix of fm_serve_bench.sh with the model's own tokenizer. usage: fm_job7_vllm.sh <HF model id> <tag>
M=$1; TAG=$2; O=/opt/t18/fm/serve; mkdir -p $O; P=/opt/t18/fm/port5
export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
say() { echo "$(date -u +%T) FM7 $*"; }
setsid /opt/vllm-venv/bin/vllm serve $M --served-model-name $TAG --dtype bfloat16 --max-model-len 4096 --max-num-seqs 64 \
    --gpu-memory-utilization 0.85 --no-enable-prefix-caching --seed 0 --host 127.0.0.1 --port 8100 > $O/${TAG}_server.log 2>&1 &
SP=$!                                    # own process group: the API server and its EngineCore children stop together
for i in $(seq 1 180); do curl -sf 127.0.0.1:8100/health > /dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
say "vllm $M up=$(curl -sf 127.0.0.1:8100/health > /dev/null && echo 1 || echo 0) $(grep -a -E 'Attention backend|Using .* backend|graph|ERROR' $O/${TAG}_server.log | tail -3 | cut -c1-160 | tr '\n' ' ')"
curl -sf 127.0.0.1:8100/health > /dev/null && bash $P/fm_serve_bench.sh $TAG 8100 $TAG $M
# stop the API server and every descendant (EngineCore holds ~80 GB and would keep the lock fd), then verify before the
# lock is released: no process of our group and no VLLM::EngineCore left
desc() { for c in $(ps -o pid= --ppid $1 2>/dev/null); do echo $c; desc $c; done; }
ALL="$SP $(desc $SP)"
kill -TERM -- -$SP 2>/dev/null; kill -TERM $ALL 2>/dev/null
for i in $(seq 1 30); do alive=$(for p in $ALL; do kill -0 $p 2>/dev/null && echo $p; done); [ -z "$alive" ] && break; sleep 2; done
kill -9 -- -$SP 2>/dev/null; kill -9 $ALL 2>/dev/null; sleep 3
for i in $(seq 1 20); do pgrep -f VLLM::EngineCore > /dev/null || break; sleep 3; done
say "vllm stopped; left of ours: $(for p in $ALL; do kill -0 $p 2>/dev/null && echo $p; done | tr '\n' ' ') EngineCore: $(pgrep -f VLLM::EngineCore | tr '\n' ' ') GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
