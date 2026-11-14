#!/bin/bash
# Eval pod (2026-11-14): our server with chunked prefill 8192, one precision per call (bf16, or FP8 decode with EPODE_FP8=1):
# positive control + divergence audit (serve_check.py), the full serving matrix 3 times with goodput (TTFT <= 500 ms,
# TPOT <= 20 ms), GPU memory sampled every second. usage: fm_job13_repeat.sh <tag>
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; CK=/opt/t18/xw23/soup6_21500_26000.f16.pt; P=/opt/t18/fm/port7
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -s /opt/t18/fm/r4/tgrouped.env ] && . /opt/t18/fm/r4/tgrouped.env
TAG=$1; O=/opt/t18/fm/serve; say() { echo "$(date -u +%T) FM13 $*"; }
$PY $P/serve_epode.py --port-dir $P --ckpt $CK --port 8200 --max-seqs 64 --max-len 4352 --chunk 8192 > $O/${TAG}_server.log 2>&1 &
SP=$!
for i in $(seq 1 120); do grep -q SERVER_READY $O/${TAG}_server.log && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
if grep -q SERVER_READY $O/${TAG}_server.log; then
  timeout 900 $PY $P/serve_check.py $P $CK 8200 > $O/serve_check_${TAG}.log 2>&1
  say "$TAG check rc=$? $(grep -a -E '^SERVE_(CHECK|AUDIT)' $O/serve_check_${TAG}.log | cut -c1-700 | tr '\n' ' ')"
  ( while kill -0 $SP 2>/dev/null; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep "^$SP," ; sleep 1; done ) > $O/${TAG}_mem.log 2>&1 &
  MP=$!
  REPEAT=3 GOODPUT="ttft:500 tpot:20" bash $P/fm_serve_bench.sh $TAG 8200 epode-saga-7b /opt/t18/fm/tok_epode
  kill $MP 2>/dev/null
  say "$TAG peak GPU memory of the server: $(awk -F', ' '{gsub(/ MiB/, "", $2); if ($2 > m) m = $2} END {print m " MiB"}' $O/${TAG}_mem.log)"
fi
kill $SP; for i in $(seq 1 15); do kill -0 $SP 2>/dev/null || break; sleep 2; done; kill -9 $SP 2>/dev/null; sleep 2
say "$TAG server stopped; alive: $(kill -0 $SP 2>/dev/null && echo yes || echo no)"
