#!/bin/bash
# Eval pod (2026-11-14): chunked prefill budget sweep of hf/serve_epode.py (bf16): --chunk 2048 / 4096 / 8192 / 16384, each
# with the positive control (incl. ~3,000-token prompts that are prefilled in chunks) and the workloads where prefill
# blocks decoding (c1, c16, c64, Poisson 16 req/s, long context at concurrency 8) plus server-side queue-time stats.
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; CK=/opt/t18/xw23/soup6_21500_26000.f16.pt; P=/opt/t18/fm/port5
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -s /opt/t18/fm/r4/tgrouped.env ] && . /opt/t18/fm/r4/tgrouped.env
O=/opt/t18/fm/serve; say() { echo "$(date -u +%T) FM12 $*"; }
for C in ${BUDGETS:-2048 4096 8192 16384}; do
  TAG=epode_bf16_chunk$C
  $PY $P/serve_epode.py --port-dir $P --ckpt $CK --port 8200 --max-seqs 64 --max-len 4352 --chunk $C > $O/${TAG}_server.log 2>&1 &
  SP=$!
  for i in $(seq 1 120); do grep -q SERVER_READY $O/${TAG}_server.log && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
  if grep -q SERVER_READY $O/${TAG}_server.log; then
    timeout 600 $PY $P/serve_check.py $P $CK 8200 > $O/serve_check_${TAG}.log 2>&1
    say "$TAG check rc=$? $(grep -a -E 'SERVE_CHECK' $O/serve_check_${TAG}.log | cut -c1-260 | tr '\n' ' ')"
    SUBSET="c1 c16 c64 r16 long8" bash $P/fm_serve_bench.sh $TAG 8200 epode-saga-7b /opt/t18/fm/tok_epode
  else say "$TAG server failed: $(tail -3 $O/${TAG}_server.log | tr '\n' ' ')"; fi
  kill $SP; for i in $(seq 1 15); do kill -0 $SP 2>/dev/null || break; sleep 2; done; kill -9 $SP 2>/dev/null; sleep 2
  say "$TAG server stopped; alive: $(kill -0 $SP 2>/dev/null && echo yes || echo no)"
done
