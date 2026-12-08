#!/bin/bash
# reserve_gpu.sh: keep ONE A40 of EVAL_GPUS reserved for our evals at
# all times, so a new checkpoint never waits for the other project's jobs to end. Takes a GPU only when it is FREE (< 1 GiB used), exactly
# like run_step_eval.sh's claim: mkdir lock gpu_lock/G, gpu_hold.py 0.9 GiB, and if a foreign process lands on it within 10 s it yields.
# Never touches anyone else's processes. run_step_eval.sh workers take the reserved GPU first (take_reserved: mkdir reserve/take_G, stop
# this daemon's holder by its exact PID, keep the lock); when nothing is reserved any more this daemon reserves the next free GPU.
# State: reserve/G.hold = holder PID of the reserved GPU G; reserve/daemon.pid. Log: results/reserve.log.
set -u; D=/opt/flag_eval; R=$D/reserve; L=$D/results/reserve.log; PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}
mkdir -p $R $D/gpu_lock; me=$$; echo $me > $R/daemon.pid
say(){ echo "$(date -u +%T) $*" >> $L; }
foreign_on(){ local u; u=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$1 '$1 == g {print $2}')
  nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$u -v k=$2 '$2 == u && $1 != k {print $1}'; }
say "reserve daemon start pid $me, GPUs [$EVAL_GPUS]"
while :; do
  held=0
  for f in $R/*.hold; do
    [ -e "$f" ] || continue; g=$(basename $f .hold); hp=$(cat $f)
    if kill -0 $hp 2>/dev/null; then held=1
    else say "holder $hp of GPU $g is gone (not taken by a worker): release"; rm -f $f; [ -d $R/take_$g ] || rmdir $D/gpu_lock/$g 2>/dev/null; fi
  done
  if [ $held = 0 ]; then
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " '$2 < 1024 && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null || continue
      CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $me 0.9 >> $R/hold.log 2>&1 & hp=$!
      sleep 10
      if [ -n "$(foreign_on $g $hp)" ]; then say "GPU $g also taken by another process right after our claim: yield"; kill $hp; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g; continue; fi
      echo $hp > $R/$g.hold; say "reserved GPU $g (holder $hp)"; break
    done
  fi
  sleep 2
done
