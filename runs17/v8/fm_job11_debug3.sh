#!/bin/bash
# Eval pod (2026-11-14): serving-engine debug 3: engine after the server's warm-up prefills (in process, threaded), then the
# real server + serve_check.py (prompt ids echoed, first tokens printed). About 5 min.
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; CK=/opt/t18/xw23/soup6_21500_26000.f16.pt; P=/opt/t18/fm/port5
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -s /opt/t18/fm/r4/tgrouped.env ] && . /opt/t18/fm/r4/tgrouped.env
O=/opt/t18/fm/serve; say() { echo "$(date -u +%T) FM11 $*"; }
timeout 600 $PY $P/engine_debug3.py $P $CK > /opt/t18/fm/engine_debug3.log 2>&1
say "debug3 rc=$? $(grep -a -E '^VARIANT2|Error' /opt/t18/fm/engine_debug3.log | cut -c1-300 | tr '\n' ' ')"
$PY $P/serve_epode.py --port-dir $P --ckpt $CK --port 8200 --max-seqs 64 --max-len 4352 > $O/epode_server_dbg.log 2>&1 &
SP=$!
for i in $(seq 1 120); do grep -q SERVER_READY $O/epode_server_dbg.log && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
timeout 600 $PY $P/serve_check.py $P $CK 8200 > $O/serve_check_dbg.log 2>&1; say "check rc=$? $(grep -a SERVE_CHECK $O/serve_check_dbg.log | cut -c1-400 | tr '\n' ' ')"
kill $SP; for i in $(seq 1 15); do kill -0 $SP 2>/dev/null || break; sleep 2; done; kill -9 $SP 2>/dev/null; sleep 2
say "server stopped; alive: $(kill -0 $SP 2>/dev/null && echo yes || echo no); GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
