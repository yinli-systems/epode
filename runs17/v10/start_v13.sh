#!/bin/bash
# Start one worker in the decay phase (run18_v13.sh, written by stage_v10d.sh). Refuses while any other process holds the
# GPU (the trainer exits at start with gpu_busy otherwise). Restarts the checkpoint keeper with --every 1000: each
# 1000-step decay checkpoint is backed up to /workspace and main/ is pruned to its newest 3 (with --every 5000 nothing
# would be pruned before 40,000, and pod M would run out of disk). usage: start_v13.sh <worker 0|1>
W=$1; R=/opt/keyframe-v12-20261106; cd $R; G=/opt/t18/stage_v10
ps -eo args | grep -E "train_text13\.py|runs17/run18|runs17/attach18" | grep -v grep | grep -q . && { echo "REFUSED: trainer, supervisor or attach helper running"; exit 1; }
[ -s runs17/run18_v13.sh ] && [ -s mix7b65_v10d.env ] && [ -e $G/STAGED_OK ] || { echo "REFUSED: stage_v10d.sh has not run here"; exit 1; }
grep -q 'DECAY=${KF_DECAY_STEPS:-$((STEPS / 5))}' launch_7b.sh || { echo "REFUSED: launcher without KF_DECAY_STEPS"; exit 1; }
. ./mix7b65_v10d.env; for d in $(echo "$KF_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do ls /opt/data17/reels65/$d/*.u16 > /dev/null 2>&1 || { echo "REFUSED: domain $d missing"; exit 1; }; done
ps -eo args | grep -q "[f]ulleval7b.py\|[e]val18.py" && { echo "REFUSED: an eval runs on this pod"; exit 1; }
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$USED" -lt 2000 ] || { echo "REFUSED: GPU still holds $USED MiB"; exit 1; }
for p in $(ps -eo pid,args | grep "[k]eep7b.py --run runs7b/main" | awk '{print $1}'); do kill $p 2>/dev/null; done; sleep 2
nohup /opt/omni-tide-20261102/.venv/bin/剪辑小模型 /opt/剪辑小模型/keep7b.py --run runs7b/main --worker $W --backup /workspace/keyframe_v12_20261106/ckpt7b \
      --outer-dir /opt/outer18/7b17 --every 1000 --keep 3 --solo >> logs/keep7b.log 2>&1 < /dev/null &
read S0 TOT D ATO REST < $G/STAGED_OK
echo "$(date -u +%FT%T) start by hand: run18_v13.sh $W (decay phase v10d from $S0: $D steps to $TOT, LR $ATO linear to a tenth; decay mix v10d)" >> logs/run18.log
ulimit -n 524288; setsid nohup bash runs17/run18_v13.sh $W > /dev/null 2>&1 < /dev/null &
sleep 3; ps -eo pid,args | grep -E "runs17/run18_v13|keep7b.py" | grep -v grep | cut -c1-110; echo STARTED worker $W
