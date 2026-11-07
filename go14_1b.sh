#!/bin/bash
# Run the whole 1B job on this pod: wait for its data build and a free GPU, train the stable phase, then the decay.
# Checkpoints every 1000 steps (about 7 GB each; 24 fit on disk), so nothing has to be pruned during the run.
# usage: go14_1b.sh <worker id>
R=/opt/keyframe-v12-20261106; cd $R; W=$1
until grep -q BUILD_DONE /opt/data14/logs/build_1b.log; do grep -q Traceback /opt/data14/logs/build_1b.log && { echo BUILD_FAILED; exit 1; }; sleep 30; done
until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 15; done
echo "STABLE_START $(date -u +%H:%M:%S) worker $W"
KF_WORKER=$W bash launch_1b14.sh stable 32 >> logs/v14_1b.log 2>&1
echo "STABLE_EXIT $? $(date -u +%H:%M:%S)"
ls runs14/1b/step_0019200.pt >/dev/null 2>&1 || { echo "NO_STABLE_END_CKPT"; exit 1; }
sleep 10
echo "DECAY_START $(date -u +%H:%M:%S)"
KF_WORKER=$W bash launch_1b14.sh decay 32 >> logs/v14_1b.log 2>&1
echo "DECAY_EXIT $? $(date -u +%H:%M:%S)"
