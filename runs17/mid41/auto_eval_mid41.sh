#!/bin/bash
# Periodic evaluation of the mid41 run (copy of runs17/stable3/auto_eval.sh) on pod M.
# Every EVERY steps (from FIRST): when step_<S>.pt is written, stop the supervisor and trainer (the checkpoint was just
# saved, so at most a few steps are lost), export the last three 1,000-step checkpoints to f16, score their equal-weight
# mean ("a<S>", the model we would release) and the single checkpoint ("s<S>") with the same queues as eval_only.sh
# (mxs control already passed and is reused), append to /opt/t18ev/stable3_eval/summary.jsonl, then resume training.
# usage: auto_eval.sh [FIRST=4000] [EVERY=2000]
FIRST=${1:-4000}; EVERY=${2:-2000}; R=/opt/keyframe-v12-20261106; E=/opt/t18ev; O=$E/stable3_eval; W=$O/weights_mid41; mkdir -p $W; cd $R
PY=/opt/omni-tide-20261102/.venv/bin/python; LOG=logs/run_mid41.log
say() { echo "$(date -u +%T) M41AUTO $*" | tee -a $O/run.log; }
ck() { printf "runs7b/mid41/step_%07d.pt" $1; }
S=$FIRST
while true; do
  while [ ! -s $(ck $S) ]; do sleep 60; done
  sleep 30                                                     # let the os.replace and the keeper settle
  sup=$(ps -eo pid,args | awk '/bash runs17\/mid41\/run_mid41.sh/ && !/awk/ {print $1}')
  tr=$(ps -eo pid,args | awk '/python train_text13.py/ && /runs7b\/mid41/ && !/awk/ {print $1}')
  [ -n "$sup" ] && kill $sup; sleep 1; [ -n "$tr" ] && kill $tr
  for i in $(seq 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ] && break; sleep 2; done
  echo "$(date -u +%FT%T) paused by auto_eval at step $S" >> $LOG; say "step $S: paused, exporting"
  for s in $((S - 2000)) $((S - 1000)) $S; do
    f=$W/s$s.f16.pt
    [ -s $f ] || [ ! -s $(ck $s) ] || $PY - $(ck $s) $f <<'PYX'
import sys, torch
c = torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)
torch.save(dict(model={k: (v.half() if torch.is_floating_point(v) else v) for k, v in c['model'].items()}, step=c.get('step')), sys.argv[2])
PYX
  done
  have=$(for s in $((S - 2000)) $((S - 1000)) $S; do [ -s $W/s$s.f16.pt ] && echo $W/s$s.f16.pt; done)
  n=$(echo "$have" | grep -c .)
  if [ $n -ge 2 ]; then
    args=$(for f in $have; do echo -n "$f:1/$n "; done)
    $PY $E/soup2728/soup3.py $W/a$S.f16.pt $args >> $O/soup.log 2>&1 && say "a$S = mean of $n checkpoints"
  fi
  bash runs17/stable3/score_model.sh m41s$S $W/s$S.f16.pt
  [ -s $W/a$S.f16.pt ] && bash runs17/stable3/score_model.sh m41a$S $W/a$S.f16.pt
  rm -f $W/s$((S - 2000)).f16.pt $W/s$((S - 1000)).f16.pt          # own f16 exports only; s$S is reused next round; training checkpoints untouched
  rm -f $W/a$((S - EVERY)).f16.pt
  say "step $S: done; resuming training"
  (nohup setsid bash runs17/mid41/run_mid41.sh > /dev/null 2>&1 < /dev/null &)
  S=$((S + EVERY))
done
