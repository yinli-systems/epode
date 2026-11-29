#!/bin/bash
# File-based job queue of this workstream (the only lock contender of the line): runs $W/jobs/pending/*.sh in name order, one at a
# time, moving each to jobs/done/ (or jobs/failed/). Jobs use lockrun themselves (lock + 30 s pause). New jobs can be dropped in at
# any time. Stops when jobs/STOP exists (checked between jobs). usage: nohup setsid jobq.sh > ../logs/jobq.log 2>&1 &
source /opt/pretrain_next/layer_redundancy/code/env.sh jobq
J=$W/jobs; mkdir -p $J/pending $J/done $J/failed
cd $W/code
while [ ! -e $J/STOP ]; do
  nx=$(ls $J/pending/*.sh 2>/dev/null | head -1)
  if [ -z "$nx" ]; then sleep 20; continue; fi
  b=$(basename $nx); echo "[$(date -u +%T)] JOB START $b"
  mv $nx $J/running_$b
  bash $J/running_$b > $W/logs/job_${b%.sh}.log 2>&1; rc=$?
  if [ $rc = 0 ]; then mv $J/running_$b $J/done/$b; else mv $J/running_$b $J/failed/$b; fi
  echo "[$(date -u +%T)] JOB END $b rc=$rc"; tail -5 $W/logs/job_${b%.sh}.log
done
echo JOBQ_STOPPED
