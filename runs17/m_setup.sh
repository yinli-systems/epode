#!/bin/bash
# New pod M (US-WA-2, same datacenter as pod A): pull from pod A's local disk over SSH what worker 1 needs, then the
# rest of A's data that has no second copy. Needs an SSH agent that pod A accepts (forwarded for this session only).
# Phase 1 (to train): environment, eval sets, code tree, worker 1's 65K shard, format data, decontamination texts.
# Phase 2 (to keep):  A's raw / mid-training data and run outputs. /opt/podB (already on /workspace and pod N) and A's
#                     old 7B checkpoints are not copied.
# usage: m_setup.sh 1|2        log: /opt/m_setup.log
H=${SRC_HOST:?set SRC_HOST=root@<address of the source pod>}; P=${SRC_PORT:?set SRC_PORT=<its ssh port>}; L=/opt/m_setup.log; PC="python3 /opt/pcopy17.py --host $H --port $P --flows ${FLOWS:-16}"
say() { echo "{\"time\": \"$(date -u +%T)\", \"stage\": \"$1\"}" | tee -a $L; }
cp1() { $PC --src $1 --dst $2 ${3:+--exclude $3} >> $L 2>&1 && say "ok $1" || say "FAIL $1"; }
if [ "$1" = 1 ]; then
  say phase1_start
  cp1 /opt/omni-tide-20261102/.venv /opt/omni-tide-20261102/.venv
  cp1 /opt/omni-tide-20261102/source /opt/omni-tide-20261102/source
  cp1 /opt/omni-tide-20261102/data /opt/omni-tide-20261102/data
  $PC --src /opt/keyframe-v12-20261106 --dst /opt/keyframe-v12-20261106 --exclude runs runs13 runs14 runs17 runs7b runs_pt reels reels_f judge pt hf5 logs \
      .inductor .inductor13 .inductor14 .inductor_e06 '.ind_proxy_*' .ind_opt17 .ind_archtest __pycache__ '*/__pycache__/*' >> $L 2>&1 && say "ok repo" || say "FAIL repo"
  cp1 /opt/evals17 /opt/evals17
  $PC --src /opt/data17 --dst /opt/data17 --exclude reels65 sync_unit sync_unit5 sync_state_test >> $L 2>&1 && say "ok data17 small" || say "FAIL data17 small"
  /opt/omni-tide-20261102/.venv/bin/python -c "import torch, triton; print('TORCH_OK', torch.__version__, triton.__version__, torch.cuda.get_device_name())" 2>&1 | tail -1 | tee -a $L
  cp1 /opt/data17/reels65 /opt/data17/reels65
  say phase1_done
else
  say phase2_start
  cp1 /opt/hf17 /opt/hf17
  for d in data13 data14 data16 e06 e06soup; do cp1 /opt/$d /opt/$d; done
  $PC --src /opt/keyframe-v12-20261106 --dst /opt/keyframe-v12-20261106 --exclude runs7b '.ind*' __pycache__ '*/__pycache__/*' >> $L 2>&1 && say "ok repo rest" || say "FAIL repo rest"
  $PC --src /opt/omni-tide-20261102 --dst /opt/omni-tide-20261102 >> $L 2>&1 && say "ok omni-tide rest" || say "FAIL omni-tide rest"
  say phase2_done
fi
