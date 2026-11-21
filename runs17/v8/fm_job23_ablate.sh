#!/bin/bash
# Eval pod (2026-11-15), review round: server ablations, one optimization off at a time against the full server
# (FP8 + mixed step + chunked prefill 8192 + all Triton paths). Per config: serve_check (positive control), then the
# matrix subset c1 c16 c64 r16 long8, 3 repeats + goodput. usage: fm_job23_ablate.sh "<name>|<env assignments>|<server args>" ...
P=/opt/t18/fm/port11; O=/opt/t18/fm/serve; CK=${CK:-/opt/t18/xw23/soup6_21500_26000.f16.pt}; PY=/opt/omni-tide-20261102/.venv/bin/python
cd /opt/keyframe-v12-20261106
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -s /opt/t18/fm/r4/tgrouped.env ] && . /opt/t18/fm/r4/tgrouped.env
for cfg in "$@"; do
  IFS='|' read -r NAME ENVS ARGS <<< "$cfg"; TAG=abl_$NAME; mkdir -p $O/$TAG
  say() { echo "$(date -u +%T) FM23 $TAG $*"; }
  env $ENVS $PY $P/serve_epode.py --port-dir $P --ckpt $CK --port 8200 --max-seqs 64 --max-len 4352 $ARGS > $O/$TAG/server.log 2>&1 &
  SP=$!
  for i in $(seq 1 180); do grep -q SERVER_READY $O/$TAG/server.log && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
  if grep -q SERVER_READY $O/$TAG/server.log; then
    env $ENVS timeout 900 $PY $P/serve_check.py $P $CK 8200 > $O/$TAG/check.log 2>&1
    say "env [$ENVS] args [$ARGS] control rc=$? $(grep -a -E '^SERVE_CHECK ' $O/$TAG/check.log | cut -c1-160)"
    SUBSET="c1 c16 c64 r16 long8" REPEAT=3 GOODPUT="ttft:500 tpot:20" bash $P/fm_serve_bench.sh $TAG 8200 epode-saga-7b /opt/t18/fm/tok_epode > $O/$TAG/bench.log 2>&1
    say "matrix done: $(grep -c ' rc=0 ' $O/$TAG/bench.log) runs rc=0, $(grep -c ' rc=[1-9]' $O/$TAG/bench.log) failed"
  else
    say "server did not start: $(tail -3 $O/$TAG/server.log | tr '\n' ' ' | cut -c1-300)"
  fi
  kill $SP; for i in $(seq 1 15); do kill -0 $SP 2>/dev/null || break; sleep 2; done; kill -9 $SP 2>/dev/null; sleep 2
  say "stopped; alive: $(kill -0 $SP 2>/dev/null && echo yes || echo no)"
done
