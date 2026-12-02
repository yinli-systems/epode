#!/bin/bash
# restart_at.sh STEP "EXTRA KEY=VAL..."：等 step_STEP.pt 落盘后，按精确 PID 停掉当前 torchrun（main1b），再用 main2.sh 续跑。
D=/opt/pretrain_next/dense1b_20261202; OUT=$D/runs/main1b; S=$(printf %07d $1); echo "$2" > $D/main2.extra
until [ -f $OUT/step_$S.pt ]; do sleep 10; done; sleep 20
P=$(pgrep -f "torchrun --standalone --nproc_per_node=2 $D/train_dense1b.py --out $OUT" | head -1)
echo "$(date -u +%FT%TZ) restart_at $1: torchrun PID=$P cmd=$(ps -o cmd= -p $P | cut -c1-120)" >> $D/KILL_LOG.txt
[ -n "$P" ] && kill -TERM $P
for i in $(seq 1 60); do pgrep -f "$D/train_dense1b.py" > /dev/null || break; sleep 5; done
pgrep -f "$D/train_dense1b.py" && { echo "$(date -u +%FT%TZ) still running, abort" >> $D/KILL_LOG.txt; exit 1; }
sleep 5; setsid nohup bash $D/main2.sh > $D/main2.sh.out 2>&1 < /dev/null &
echo "$(date -u +%FT%TZ) relaunched main2 extra=[$2]" >> $D/KILL_LOG.txt
