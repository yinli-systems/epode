#!/bin/bash
# After the LR proxy finishes and the subset copy is in place, run the 49K-tokenizer proxy on the matched subset (3800 steps).
cd /opt/keyframe-v12-20261106
until grep -qE "PROXY_DONE|TRAIN_FAILED" runs17/proxy_lr3e3.out 2>/dev/null && grep -q COPY_DOWN_DONE /opt/data17/copy_down.log 2>/dev/null; do sleep 30; done
runs17/proxy.sh tok49 KF_REELS=/opt/data17/sub49 KF_STEPS=3800 > runs17/proxy_tok49.out 2>&1

