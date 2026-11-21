#!/bin/bash
# mid41 periodic evaluation, pod-M half (replaces auto_eval_mid41.sh, 2026-11-21): the trainer is NOT stopped.
# At steps FIRST, FIRST+EVERY, ...: when step_<S>.pt exists, export the last three 1,000-step checkpoints to f16 on the
# CPU (nice), build their equal-weight mean a<S> (soup3.py, CPU), copy s<S> and a<S> to /workspace/kf_eval41/ with an md5
# read-back, then write READY_<S>. The eval pod (eval41_score.sh) scores them with the same lm-eval queues as
# score_model.sh. Own f16 exports are removed after the verified copy; training checkpoints are never touched.
# usage: eval41_export.sh [FIRST=15000] [EVERY=6000] [LAST=27000]
FIRST=${1:-15000}; EVERY=${2:-6000}; LAST=${3:-27000}
R=/opt/keyframe-v12-20261106; E=/opt/t18ev; W=$E/stable3_eval/weights_mid41; X=/workspace/kf_eval41; mkdir -p $W $X; cd $R
PY=/opt/omni-tide-20261102/.venv/bin/python
say() { echo "$(date -u +%T) M41EXP $*" | tee -a $E/stable3_eval/run.log; }
ck() { printf "runs7b/mid41/step_%07d.pt" $1; }
put() {
  src=$1; dst=$X/$2; [ -e $dst ] && { say "refuse: $dst exists"; return 1; }
  a=$(nice -n 19 md5sum $src | cut -c1-32); cp $src $dst.part && mv $dst.part $dst; b=$(nice -n 19 md5sum $dst | cut -c1-32)
  [ "$a" = "$b" ] && { echo $a > $dst.md5; say "copied $2 md5 ${a:0:12}"; } || { say "MISMATCH $2"; return 1; }
}
S=$FIRST
while [ $S -le $LAST ]; do
  while [ ! -s $(ck $S) ]; do sleep 60; done
  sleep 120                                                  # let the async write finish its rename and the keeper settle
  say "step $S: exporting (trainer keeps running)"
  # lean export (2026-11-21 08:30): s<S> and the mean a<S> straight from the training checkpoints, 2 x 14 GB on disk
  ins=$(for s in $S $((S - 1000)) $((S - 2000)); do [ -s $(ck $s) ] && echo -n "$(ck $s) "; done)
  ok=1
  nice -n 19 $PY $R/runs17/mid41/export41.py $W $S $ins >> $E/stable3_eval/soup.log 2>&1 && say "s$S and a$S exported from: $ins" || ok=0
  put $W/s$S.f16.pt m41s$S.f16.pt || ok=0
  [ -s $W/a$S.f16.pt ] && { put $W/a$S.f16.pt m41a$S.f16.pt || ok=0; }
  if [ $ok = 1 ]; then
    rm -f $W/s$S.f16.pt $W/a$S.f16.pt
    date -u +%FT%T > $X/READY_$S; say "step $S: READY for the eval pod"
  else
    say "step $S: export or copy failed; local exports kept for a retry"
  fi
  S=$((S + EVERY))
done
say "EXPORT41_DONE"
