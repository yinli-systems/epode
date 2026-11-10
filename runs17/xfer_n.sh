#!/bin/bash
# Pod N side of the A -> N move (stage17.py unpack), running while A still packs.
X=/workspace/keyframe_v12_20261106/xfer_n; S=/opt/stage17.py
python3 $S unpack --stage $X/repo --dst /opt/keyframe-v12-20261106 --jobs 8 | tail -1
python3 $S unpack --stage $X/source --dst /opt/omni-tide-20261102/source --jobs 4 | tail -1
python3 $S unpack --stage $X/venv --dst /opt/omni-tide-20261102/.venv --jobs 8 | tail -1
/opt/omni-tide-20261102/.venv/bin/python -c "import torch, triton; print('TORCH_OK', torch.__version__, triton.__version__, torch.cuda.get_device_name())" 2>&1 | tail -1
python3 $S unpack --stage $X/reels65 --dst /opt/data17/reels65 --jobs 8
echo XFER_N_DONE $(date -u +%T)
