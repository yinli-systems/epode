#!/bin/bash
# Eval pod (2026-11-14): Epode Saga 7B served by hf/serve_epode.py (continuous batching on the Triton decoder, bf16), positive
# control against generate() (tools/fastmoe/serve_check.py), then the serving matrix of fm_serve_bench.sh.
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; CK=/opt/t18/xw23/soup6_21500_26000.f16.pt; P=/opt/t18/fm/port5
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -s /opt/t18/fm/r4/tgrouped.env ] && . /opt/t18/fm/r4/tgrouped.env
O=/opt/t18/fm/serve; mkdir -p $O; say() { echo "$(date -u +%T) FM6 $*"; }
TAG=${1:-epode_bf16}; shift; EXTRA="$*"                         # e.g. fm_job6.sh epode_fp8  (with EPODE_FP8=1 in the env)
$PY $P/serve_epode.py --port-dir $P --ckpt $CK --port 8200 --max-seqs 64 --max-len 4352 $EXTRA > $O/${TAG}_server.log 2>&1 &
SP=$!
for i in $(seq 1 120); do grep -q SERVER_READY $O/${TAG}_server.log && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
say "server $TAG $(grep -a -E 'ENGINE|SERVER_READY|Error' $O/${TAG}_server.log | tail -3 | tr '\n' ' ')"
if grep -q SERVER_READY $O/${TAG}_server.log; then
  # positive control before and after the load matrix: server greedy outputs vs generate(), prompt ids echoed
  timeout 600 $PY $P/serve_check.py $P $CK 8200 > $O/serve_check_${TAG}_pre.log 2>&1
  say "check before rc=$? $(grep -a -E 'SERVE_CHECK' $O/serve_check_${TAG}_pre.log | cut -c1-400 | tr '\n' ' ')"
  bash $P/fm_serve_bench.sh $TAG 8200 epode-saga-7b /opt/t18/fm/tok_epode
  timeout 600 $PY $P/serve_check.py $P $CK 8200 > $O/serve_check_${TAG}_post.log 2>&1
  say "check after rc=$? $(grep -a -E 'SERVE_CHECK' $O/serve_check_${TAG}_post.log | cut -c1-400 | tr '\n' ' ')"
fi
kill $SP; for i in $(seq 1 15); do kill -0 $SP 2>/dev/null || break; sleep 2; done; kill -9 $SP 2>/dev/null; sleep 2
say "server stopped; alive: $(kill -0 $SP 2>/dev/null && echo yes || echo no); GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
