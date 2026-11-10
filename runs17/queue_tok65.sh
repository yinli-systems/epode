#!/bin/bash
# After the MTP proxy finishes on this pod, run the 65K-tokenizer proxy on the matched subset (same bytes as tok49: 3632 steps).
cd /opt/keyframe-v12-20261106
until grep -qE "PROXY_DONE|TRAIN_FAILED" runs17/proxy_mtp03.out 2>/dev/null; do sleep 30; done
runs17/proxy.sh tok65 KF_REELS=/opt/data17/sub65 KF_CFG=runs17/cfg_proxy65.json KF_TOK=tok17/bpe65536_r1.json KF_STEPS=3632 > runs17/proxy_tok65.out 2>&1

