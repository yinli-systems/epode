#!/bin/bash
# Throughput workstream queue: each line of the job file is one run "NAME CFG MICRO ACCUM STOP VAR=VAL ...", run under the GPU lock,
# one lock acquisition per run (other workstreams can interleave). An nvidia-smi sampler records power / clocks per run.
# TMO=<seconds> per-run timeout (default 1500). DOM=<domain> in the extra vars picks the reel domain (default real); REELS=, SEED=, WARMUP= are read by run_pair_fast.sh.
# usage: setsid nohup bash fast_queue2.sh JOBFILE > logs/fast_queue_<tag>.out 2>&1 &
B=/opt/pretrain_next/bench; cd $B
NOMAP="KF_FP8_PACK_TUNING_MAP= KF_QK_TILES= KF_FP8_BWD_RECOMPUTE24_REPORT="
BEST="KF_TE=1 KF_DG_WGRAD=1"
while read -r NAME CFG MICRO ACC STOP EXTRA; do
  [ -z "$NAME" ] || [ "${NAME:0:1}" = "#" ] && continue
  [ -e logs/$NAME.log ] && { echo "skip $NAME (log exists)"; continue; }
  DOM=real; TMO=1500; for kv in $EXTRA; do case $kv in DOM=*) DOM=${kv#DOM=};; TMO=*) TMO=${kv#TMO=};; esac; done
  echo "$(date -u +%FT%TZ) wait-lock $NAME"
  flock /opt/pretrain_next/.gpu_lock bash -c "
    nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader -lms 1000 > logs/${NAME}_smi.csv & SMI=\$!; bash cpu_sampler.sh logs/${NAME}_cpu.csv & CPUS=\$!
    echo \"\$(date -u +%FT%TZ) start $NAME\"
    timeout $TMO bash run_pair_fast.sh $NAME $CFG $MICRO $ACC $DOM $STOP $NOMAP $BEST $EXTRA
    echo \"\$(date -u +%FT%TZ) end $NAME rc=\$?\"
    kill \$SMI \$CPUS"
  sleep 5
done < "$1"
echo "$(date -u +%FT%TZ) queue done $1"
