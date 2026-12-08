#!/bin/bash
# Pod N (EUR-IS-1) as DiLoCo worker 0: pull code, venv and worker 0's data shard from pod A (N connects out; nothing
# connects in). Progress: /opt/n_setup.log (one JSON line per event). Rerunnable: pcopy17 skips files already complete.
set -u
K=/root/.ssh/n2a_ed25519; H=${SRC_HOST:?set SRC_HOST=root@<address of the source pod>}; P=${SRC_PORT:?set SRC_PORT=<its ssh port>}; L=/opt/n_setup.log
PC="python3 /opt/pcopy17.py --host $H --port $P --key $K"
say() { echo "{\"time\": \"$(date -u +%T)\", \"stage\": \"$1\"}" >> $L; }
say start
$PC --src /opt/keyframe-v12-20261106 --dst /opt/keyframe-v12-20261106 --flows 8 --exclude runs runs13 runs14 runs17 runs7b runs_pt \
    reels reels_f judge pt hf5 logs tok .inductor .inductor13 .inductor14 .inductor_e06 '.ind_proxy_*' __pycache__ '*/__pycache__/*' >> $L 2>&1 \
    && say code_ok || say code_FAIL
$PC --src /opt/omni-tide-20261102/source --dst /opt/omni-tide-20261102/source --flows 4 --exclude __pycache__ '*/__pycache__/*' >> $L 2>&1 && say source_ok || say source_FAIL
$PC --src /opt/omni-tide-20261102/.venv --dst /opt/omni-tide-20261102/.venv --flows 12 >> $L 2>&1 && say venv_ok || say venv_FAIL
/opt/omni-tide-20261102/.venv/bin/python -c "import torch, triton; print('TORCH_OK', torch.__version__, triton.__version__, torch.cuda.get_device_name())" >> $L 2>&1
say data_start
$PC --src /opt/podB/opt/data17/reels65 --dst /opt/data17/reels65 --flows 16 >> $L 2>&1 && say data_ok || say data_FAIL
say done
