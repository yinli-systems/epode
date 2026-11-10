#!/bin/bash
# Compute-matched control for MTP: the baseline with 13% more tokens (MTP costs ~13% more compute per token at 7B).
cd /opt/keyframe-v12-20261106
until grep -qE "PROXY_DONE|TRAIN_FAILED" runs17/proxy_tok49.out 2>/dev/null; do sleep 30; done
runs17/proxy.sh baselong KF_STEPS=4300 > runs17/proxy_baselong.out 2>&1

