#!/bin/bash
# Pod M queue after the arm-B ablation (2026-11-23): the GPU is fully used by arm B (271 of 275 GB), so the proxy
# experiments wait for it. Then MoE seed 17, dense iso-active, MoE seed 18. Log runs17/abl42/queue_m.log
R=/opt/keyframe-v12-20261106; Q=$R/runs17/abl42; L=$Q/queue_m.log
until [ -e $R/runs7b/mid41B/step_0015000.pt ] && ! pgrep -f "train_text13.py.*runs7b/mid41B" > /dev/null; do sleep 60; done
echo "$(date -u +%T) QUEUEM arm B finished, proxies start" >> $L
for job in "moe_s17 KF_SEED=17" "dense_s17 KF_SEED=17 KF_CFG=runs17/abl42/cfg_proxy65_dense.json" "moe_s18 KF_SEED=18"; do
  set -- $job; n=$1; shift; bash $Q/proxy_m.sh $n "$@" >> $L 2>&1; echo "$(date -u +%T) QUEUEM $n finished" >> $L
done
echo "$(date -u +%T) QUEUEM_DONE" >> $L
