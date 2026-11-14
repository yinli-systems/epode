#!/bin/bash
# avg8 off the training GPUs (2026-11-14). avg8_watch5.sh scored beside the trainers: at step 25,000 that cut N from 102k
# to 78k tok/s for 70 min and M from 104k to 82k for 30 min (~9% of all training time). This script never uses the GPU:
#   N: export N_<s> (xw20.py, CPU) -> the operator's relay (xw_relay_local.sh) copies it to M and writes sent_N_<s>
#      -> N drops its export.
#   M: marks its own export as sent (the relay must not copy it to N), exports M_<s>, waits for N_<s>, makes the
#      two-worker mean avg_<s>, copies it to /workspace/kf_eval28/avg8q/avg_<s>.f16.pt (written once, then <name>.md5),
#      drops M_<s> / N_<s>; keeps avg_<s> on the 5000-step milestones (releases use the mean).
#      If N_<s> has not arrived WAIT s after M's export, M_<s> is published alone as w1_<s>.
# The eval pod (evalpod_avg8.sh) scores what is published. usage: avg8_watch6.sh <N|M> [every=1000] [min_step=26500] [wait_s=10800]
R=/opt/keyframe-v12-20261106; cd $R || exit 1; ME=$1; EVERY=${2:-1000}; MIN=${3:-26500}; WAIT=${4:-10800}; MILESTONE=5000
X=/opt/t18/xw6; Q=/workspace/kf_eval28/avg8q; mkdir -p $X
case $ME in N|M) ;; *) echo "worker N or M"; exit 2 ;; esac
[ $ME = M ] && mkdir -p $Q
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
PY=/opt/omni-tide-20261102/.venv/bin/python
say() { echo "$(date -u +%T) AVG8Q $*"; }
pub() {   # <local file> <published name>. /workspace rules (relay18.py): each object is written once under its final name, never
          # renamed or listed; the .md5 marker is written last and the eval pod reads only after it, checking the md5 itself.
          # Bandwidth-limited so the outer-sync store on /workspace keeps its share. Nothing on /workspace is deleted here.
  local m; [ -e $Q/$2.md5 ] && return 0; m=$(md5sum $1 | cut -c1-32) || return 1
  rsync --bwlimit=150000 --inplace $1 $Q/$2 && echo $m > $Q/$2.md5
}
while true; do
  for ck in $(ls runs7b/main/step_*.pt 2>/dev/null | sort -r); do
    s=$((10#$(basename $ck .pt | sed 's/step_//'))); [ $((s % EVERY)) -eq 0 ] && [ $s -gt $MIN ] || continue
    own=$X/${ME}_$s.f16.pt
    if [ $ME = N ]; then
      if [ -e $X/sent_N_$s ]; then [ -e $own ] && { rm -f $own; say "step $s: M has it, export dropped"; }; continue; fi
      [ -s $own ] || { nice -n 10 $PY xw20.py export $ck $own.part >> $X/xw6.log 2>&1 && mv $own.part $own && say "step $s exported for M" || say "step $s: export failed"; }
      continue
    fi
    [ -e $X/pub_$s ] && continue
    touch $X/sent_M_$s
    [ -s $own ] || { nice -n 10 $PY xw20.py export $ck $own.part >> $X/xw6.log 2>&1 && mv $own.part $own && say "step $s exported" || { say "step $s: export failed"; continue; }; }
    peer=$X/N_$s.f16.pt; avg=$X/avg_$s.f16.pt
    if [ -s $peer ]; then
      [ -s $avg ] || { nice -n 10 $PY xw20.py mean $avg.part $own $peer >> $X/xw6.log 2>&1 && mv $avg.part $avg; } || { say "step $s: mean failed"; rm -f $avg.part; continue; }
      pub $avg avg_$s.f16.pt || { say "step $s: publish failed"; continue; }
      touch $X/pub_$s; rm -f $own $peer; [ $((s % MILESTONE)) -eq 0 ] || rm -f $avg
      say "step $s: mean published ($(grep -a "XW_MEAN $avg" $X/xw6.log | tail -1 | sed 's/.*sha //'))"
    elif [ $(( $(date +%s) - $(stat -c %Y $own) )) -gt $WAIT ]; then
      pub $own w1_$s.f16.pt && touch $X/pub_$s && rm -f $own && say "step $s: N's weights did not arrive, worker 1 alone published"
    fi
  done
  sleep 120
done
