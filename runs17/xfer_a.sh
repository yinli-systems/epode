#!/bin/bash
# Pod A side of the A -> N move through /workspace (stage17.py pack): code, source, venv, then worker 0's 65K shard.
X=/workspace/keyframe_v12_20261106/xfer_n; PY=/opt/omni-tide-20261102/.venv/bin/python; S=/opt/keyframe-v12-20261106/stage17.py; mkdir -p $X
$PY $S pack --src /opt/keyframe-v12-20261106 --stage $X/repo --jobs 8 --exclude runs runs13 runs14 runs17 runs7b runs_pt reels reels_f judge pt hf5 \
    logs tok .inductor .inductor13 .inductor14 .inductor_e06 '.ind_proxy_*' | tail -1
$PY $S pack --src /opt/omni-tide-20261102/source --stage $X/source --jobs 4 | tail -1
$PY $S pack --src /opt/omni-tide-20261102/.venv --stage $X/venv --chunk-gb 1 --jobs 8 | tail -1
$PY $S pack --src /opt/podB/opt/data17/reels65 --stage $X/reels65 --chunk-gb 4 --jobs 12
echo XFER_A_DONE $(date -u +%T)
