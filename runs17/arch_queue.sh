#!/bin/bash
# Tier-1 architecture proxies on pod N (one B300): 0.3B/0.11B-active MoE, 3632 steps x 262K = 0.95B tokens of the 65K
# 7B stable mix, same seed and data order; held-out BPB decides. Each run ~25-30 min. Progress: runs17/arch_queue.log
# usage: arch_queue.sh            (edit QUEUE to add candidates; runs that already have an .eval.json are skipped)
R=/opt/keyframe-v12-20261106; cd $R
COMMON="KF_REELS=/opt/data17/sub65 KF_TOK=tok17/bpe65536_r1.json KF_STEPS=3632 KF_LR=3e-3"
QUEUE="
a_base    KF_CFG=runs17/cfg_proxy65.json
a_gdn     KF_CFG=runs17/cfg_proxy65.json KF_ARCH=gdn
a_mhc     KF_CFG=runs17/cfg_proxy65.json KF_ARCH=mhc
a_base18  KF_CFG=runs17/cfg_proxy65.json KF_SEED=18
a_deep    KF_CFG=runs17/cfg_proxy65_deep.json
a_g2      KF_CFG=runs17/cfg_proxy65_g2.json
a_fine    KF_CFG=runs17/cfg_proxy65_fine.json
a_gdnmhc  KF_CFG=runs17/cfg_proxy65.json KF_ARCH=gdn+mhc
"
echo "$QUEUE" | grep -v '^\s*$' | while read -r NAME ENVS; do
  [ -s runs17/proxy_$NAME.eval.json ] && { echo "$(date -u +%T) skip $NAME (done)"; continue; }
  echo "$(date -u +%T) START $NAME $ENVS"
  bash runs17/proxy.sh $NAME $COMMON $ENVS > runs17/proxy_$NAME.out 2>&1
  echo "$(date -u +%T) END $NAME $(tail -1 runs17/proxy_$NAME.out | cut -c1-120) | $(grep '"loss"' runs17/proxy_$NAME/log.jsonl 2>/dev/null | tail -1 | grep -o '"step": [0-9]*, "loss": [0-9.]*') tok_s $(grep '"loss"' runs17/proxy_$NAME/log.jsonl 2>/dev/null | tail -1 | grep -o '"tok_s": [0-9]*' | cut -d' ' -f2)"
  $R/../omni-tide-20261102/.venv/bin/python runs17/arch17_report.py 2>/dev/null | tail -12
done
echo "$(date -u +%T) QUEUE_DONE"
