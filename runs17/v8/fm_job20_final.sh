#!/bin/bash
# Eval pod (2026-11-14), round 3d: prefill fused with decode, final: --mixed 1 --mixed-max 2048, size-dependent experts.
#   fm_job15_gprefill.sh check        gprefill_check.py: graph vs eager prefill (KV, first token, 32 decode steps, ms)
#   fm_job15_gprefill.sh serve <tag>  as fm_job13_repeat.sh (chunk 8192, serve_check + audit, matrix x3 with goodput,
#                                      GPU memory) with --mixed 1; EPODE_FP8=1 in the environment for FP8
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; CK=/opt/t18/xw23/soup6_21500_26000.f16.pt; P=/opt/t18/fm/port10
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -s /opt/t18/fm/r4/tgrouped.env ] && . /opt/t18/fm/r4/tgrouped.env
O=/opt/t18/fm/serve; say() { echo "$(date -u +%T) FM20 $*"; }
if [ "$1" = check ]; then
  timeout 1500 $PY $P/mixed_check.py $P $CK > $O/mixed_check_final.log 2>&1
  say "check rc=$? $(grep -a -E '^MIXED|Error|error' $O/mixed_check_final.log | cut -c1-400 | tr '\n' ' ')"
  exit 0
fi
TAG=$2
$PY $P/serve_epode.py --port-dir $P --ckpt $CK --port 8200 --max-seqs 64 --max-len 4352 --chunk 8192 --mixed 1 > $O/${TAG}_server.log 2>&1 &
SP=$!
for i in $(seq 1 180); do grep -q SERVER_READY $O/${TAG}_server.log && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
say "$TAG $(grep -a -E 'ENGINE|SERVER_READY|Error' $O/${TAG}_server.log | cut -c1-200 | tr '\n' ' ')"
if grep -q SERVER_READY $O/${TAG}_server.log; then
  timeout 900 $PY $P/serve_check.py $P $CK 8200 > $O/serve_check_${TAG}.log 2>&1
  say "$TAG check rc=$? $(grep -a -E '^SERVE_(CHECK|AUDIT)' $O/serve_check_${TAG}.log | cut -c1-700 | tr '\n' ' ')"
  ( while kill -0 $SP 2>/dev/null; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep "^$SP," ; sleep 1; done ) > $O/${TAG}_mem.log 2>&1 &
  MP=$!
  REPEAT=3 GOODPUT="ttft:500 tpot:20" bash $P/fm_serve_bench.sh $TAG 8200 epode-saga-7b /opt/t18/fm/tok_epode
  kill $MP 2>/dev/null
  timeout 900 $PY $P/serve_check.py $P $CK 8200 > $O/serve_check_${TAG}_after.log 2>&1
  say "$TAG check after load rc=$? $(grep -a -E '^SERVE_CHECK ' $O/serve_check_${TAG}_after.log | cut -c1-300)"
  say "$TAG peak GPU memory of the server: $(awk -F', ' '{gsub(/ MiB/, "", $2); if ($2 > m) m = $2} END {print m " MiB"}' $O/${TAG}_mem.log)"
fi
kill $SP; for i in $(seq 1 15); do kill -0 $SP 2>/dev/null || break; sleep 2; done; kill -9 $SP 2>/dev/null; sleep 2
say "$TAG server stopped; alive: $(kill -0 $SP 2>/dev/null && echo yes || echo no)"
