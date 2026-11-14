#!/bin/bash
# Eval pod (2026-11-14): one public model served by SGLang (/opt/sglang-venv, bf16, Triton attention and PyTorch sampling:
# flashinfer's JIT fails on sm_120; radix cache off like vLLM's prefix cache; at most 64 running requests; context 4096),
# then the serving matrix of fm_serve_bench.sh with the model's own tokenizer. usage: fm_job8_sglang.sh <HF model id> <tag>
M=$1; TAG=$2; O=/opt/t18/fm/serve; mkdir -p $O; P=/opt/t18/fm/port5
export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PATH=/opt/sglang-venv/bin:$PATH        # ninja for SGLang's JIT kernels during graph capture
export SGLANG_ENABLE_JIT_DEEPGEMM=0      # DeepGEMM JIT needs NVCC >= 12.9 (pod: 12.8) and targets sm90/sm100; Triton kernels instead
say() { echo "$(date -u +%T) FM8 $*"; }
setsid /opt/sglang-venv/bin/python -m sglang.launch_server --model-path $M --served-model-name $TAG --dtype bfloat16 \
    --attention-backend triton --sampling-backend pytorch --disable-radix-cache --max-running-requests 64 --context-length 4096 \
    --mem-fraction-static 0.8 --random-seed 0 --host 127.0.0.1 --port 8300 > $O/${TAG}_server.log 2>&1 &
SP=$!                                    # own process group: server, scheduler and detokenizer stop together
for i in $(seq 1 180); do curl -sf 127.0.0.1:8300/health > /dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
say "sglang $M up=$(curl -sf 127.0.0.1:8300/health > /dev/null && echo 1 || echo 0) $(grep -a -E 'backend|cuda graph|Error|error' $O/${TAG}_server.log | tail -3 | cut -c1-160 | tr '\n' ' ')"
curl -sf 127.0.0.1:8300/health > /dev/null && bash $P/fm_serve_bench.sh $TAG 8300 $TAG $M
desc() { for c in $(ps -o pid= --ppid $1 2>/dev/null); do echo $c; desc $c; done; }
ALL="$SP $(desc $SP)"
kill -TERM -- -$SP 2>/dev/null; kill -TERM $ALL 2>/dev/null
for i in $(seq 1 30); do alive=$(for p in $ALL; do kill -0 $p 2>/dev/null && echo $p; done); [ -z "$alive" ] && break; sleep 2; done
kill -9 -- -$SP 2>/dev/null; kill -9 $ALL 2>/dev/null; sleep 3
say "sglang stopped; left of ours: $(for p in $ALL; do kill -0 $p 2>/dev/null && echo $p; done | tr '\n' ' ') sglang procs: $(pgrep -f 'sglang' | tr '\n' ' ') GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
