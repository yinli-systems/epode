#!/bin/bash
# Start mid-training on this pod once its data is ready and the GPU has no other client (baselines and bench finished).
# usage: mid14_go.sh <worker id>
R=/opt/keyframe-v12-20261106; cd "$R"; mkdir -p runs14
until grep -q MID_DATA_READY /opt/data14/logs/mid14_data.log 2>/dev/null; do
  grep -qE 'FAILED|NOT_DONE' /opt/data14/logs/mid14_data.log 2>/dev/null && { echo "DATA_FAILED"; exit 1; }; sleep 20; done
until grep -q AUTO_DONE runs14/auto14.log && ! pgrep -f 'eval_hf14.py|run_baselines14|train_text13.py' >/dev/null \
      && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 20; done
echo "MID_START $(date -u +%H:%M:%S) worker $1"
KF_WORKER=$1 bash launch_mid14.sh >> logs/mid14.log 2>&1
echo "MID_EXIT $? $(date -u +%H:%M:%S)"
