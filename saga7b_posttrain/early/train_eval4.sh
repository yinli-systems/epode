#!/bin/bash
# train_eval.sh NAME MODE INIT DATA STEPS LR [extra args...]   MODE = lc16k | sft4k
# waits for any running ev.sh/trainer, trains, then runs ev.sh on the final checkpoint.
set -u; source /opt/saga_loop/code/env.sh
N=$1; MODE=$2; INIT=$3; DATA=$4; STEPS=$5; LR=$6; shift 6
while pgrep -f "saga_loop/code/ev" >/dev/null || pgrep -f "lc_train.py|saga_deep_train_sft.py|saga_deep_train_dpo.py" >/dev/null; do sleep 30; done
logmd "TRAIN_START $N mode=$MODE init=$INIT data=$DATA steps=$STEPS lr=$LR $*"
cd $CHAT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ $MODE = lc16k ]; then
  LC_SEQ=${LC_SEQ:-16384} LC_CKPT=${LC_CKPT:-8} $PY_TRAIN $L/code/lc_train.py --kind saga7b --init $INIT --data $DATA --out $L/runs/$N --steps $STEPS \
    --micro 1 --accum ${ACCUM:-16} --lr $LR --emb-lr 5e-6 --warmup 20 --no-reinit-special --val-every 100 --save-every 100000 "$@" > $L/logs/train_$N.log 2>&1
else
  $PY_TRAIN $HERE/saga_deep_train_sft.py --kind saga7b --init $INIT --data $DATA --out $L/runs/$N --steps $STEPS \
    --micro 2 --accum ${ACCUM:-32} --lr $LR --emb-lr 5e-6 --warmup 20 --no-reinit-special --val-every 100 --save-every 100000 "$@" > $L/logs/train_$N.log 2>&1
fi
CK=$(ls -t $L/runs/$N/step_*.pt 2>/dev/null | head -1)
[ -z "$CK" ] && { logmd "TRAIN_FAIL $N $(grep -m1 -A3 Traceback $L/logs/train_$N.log | tr '\n' ' ' | cut -c1-300)"; exit 1; }
logmd "TRAIN_DONE $N $CK $(grep val_loss $L/logs/train_$N.log | tail -1 | cut -c1-200)"
echo $N > $L/cur_ev; bash $L/code/ev4.sh $N $CK > $L/logs/ev_$N.log 2>&1
