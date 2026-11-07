#!/bin/bash
cd /opt/keyframe-v12-20261106
until [ -s runs13/main/step_0016000.pt ] && ! pgrep -f train_text13 >/dev/null; do sleep 20; done
sleep 10; . ./v13_mix.env; M=$(/opt/omni-tide-20261102/.venv/bin/python mix13.py reels13 "$KF_DECAY_MIX"); echo DECAY $(date -u +%H:%M:%S) $M
KF_DECAY_MIX="$M" KF_MIX=unused KF_OUTER_DIR=/workspace/keyframe_v12_20261106/outer/v13d KF_WORKER=0 KF_STEPS=20000 nohup bash launch_text13.sh decay 64 >> logs/v13.log 2>&1 &
