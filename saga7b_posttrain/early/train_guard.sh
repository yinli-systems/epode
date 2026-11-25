#!/bin/bash
# train_guard.sh NAME INIT DATA STEPS LR WARMUP MICRO ACCUM CKPT -- resilient long training:
#  - auto-resume from the newest checkpoint if the trainer dies (OOM, NaN, crash), up to 4 restarts, new data seed each time,
#    LR scaled to the remaining part of the schedule (linear approx), short re-warmup
#  - NaN/inf or loss > 3x the median of the last 50 logged losses -> kill + resume from last checkpoint with LR x0.7
#  - final checkpoint path written to runs/NAME/FINAL.txt
source /opt/saga_loop/code/env.sh; cd $CHAT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=$1; INIT=$2; DATA=$3; STEPS=$4; LR=$5; WU=$6; MI=$7; AC=$8; CK=$9
OUT=$L/runs/$N; mkdir -p $OUT; DONE=0; CUR_INIT=$INIT; REM=$STEPS; CUR_LR=$LR; SEED=20261125
for ATT in 0 1 2 3 4; do
  O=$OUT; [ $ATT -gt 0 ] && O=${OUT}_res$ATT; LG=$L/logs/train_${N}_a$ATT.log
  logmd "TRAIN_SEG $N attempt=$ATT init=$CUR_INIT steps=$REM lr=$CUR_LR micro=$MI accum=$AC ckpt=$CK out=$O"
  LC_THETA_G=4000000 LC_SEQ=16384 LC_CKPT=$CK $PY_TRAIN $L/code/lc_train.py --kind saga7b --init $CUR_INIT --data $DATA --out $O --steps $REM \
    --micro $MI --accum $AC --lr $CUR_LR --emb-lr $(python3 -c "print($CUR_LR/3)") --warmup $WU --no-reinit-special --val-every 500 --save-every 2000 --seed $((SEED + ATT)) > $LG 2>&1 &
  P=$!; BAD=0
  while kill -0 $P 2>/dev/null; do
    sleep 60
    if python3 - "$LG" <<'PY'
import json, sys, math, statistics
L = []
for l in open(sys.argv[1]):
    if '"loss"' in l:
        try: L.append(json.loads(l)['loss'])
        except Exception: pass
if not L: sys.exit(1)
x = L[-1]
bad = (not math.isfinite(x)) or (len(L) > 60 and x > 3 * statistics.median(L[-50:]))
sys.exit(0 if bad else 1)
PY
    then BAD=1; logmd "TRAIN_GUARD $N loss NaN/spike in attempt $ATT -> stopping to resume from last checkpoint"; pkill -P $P; kill $P; sleep 20; break; fi
  done
  wait $P 2>/dev/null
  LAST=$(ls -t $O/step_*.pt 2>/dev/null | head -1)
  if [ -n "$LAST" ]; then
    S=$(python3 -c "import re;print(int(re.findall(r'step_(\d+)',open('/dev/stdin').read())[0]))" <<< "$LAST")
    if [ $S -ge $((REM - 5)) ] && [ $BAD = 0 ]; then echo $LAST > $OUT/FINAL.txt; logmd "TRAIN_GUARD $N finished: $LAST"; DONE=1; break; fi
    REM=$((REM - S)); CUR_INIT=$LAST
  fi
  [ $REM -lt 50 ] && { echo ${LAST:-$CUR_INIT} > $OUT/FINAL.txt; DONE=1; break; }
  F=$(python3 -c "print(round($REM / $STEPS, 4))"); CUR_LR=$(python3 -c "print($LR * $F * (0.7 if $BAD else 1.0))"); WU=20
  logmd "TRAIN_GUARD $N trainer stopped (attempt $ATT, bad=$BAD) -> resuming from ${CUR_INIT} with $REM steps left, lr $CUR_LR; tail: $(grep -m1 -E 'Error|Traceback' $LG | cut -c1-150)"
  sleep 30
done
[ $DONE = 1 ] || { logmd "TRAIN_FAIL $N guard gave up"; exit 1; }
