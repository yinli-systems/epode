#!/bin/bash
# One-off export of the two-worker mean at a half-thousand step S (decay checkpoints the 1000-step exporter skips),
# same path as avg8_watch6.sh, from runs7b/main/step_<S>.pt: CPU only, nice 10, 4 threads. usage: xw_half.sh <N|M> <S>
R=/opt/keyframe-v12-20261106; cd $R || exit 1; ME=$1; s=${2:?step}; X=/opt/t18/xw6; Q=/workspace/kf_eval28/avg8q
ck=runs7b/main/step_$(printf %07d $s).pt; [ -s $ck ] || { echo "no $ck"; exit 1; }
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
PY=/opt/omni-tide-20261102/.venv/bin/python; say() { echo "$(date -u +%T) XWHALF $s $*"; }
own=$X/${ME}_$s.f16.pt
[ $ME = M ] && touch $X/sent_M_$s
[ -s $own ] || { nice -n 10 $PY xw20.py export $ck $own.part >> $X/xw6.log 2>&1 && mv $own.part $own && say "exported" || { say "export failed"; exit 1; }; }
[ $ME = N ] && { say "N done; the relay copies it to M"; exit 0; }
peer=$X/N_$s.f16.pt; avg=$X/avg_$s.f16.pt
for i in $(seq 240); do [ -s $peer ] && [ -e $X/.done_N_$s -o $(( $(date +%s) - $(stat -c %Y $peer) )) -gt 90 ] && break; sleep 30; done
[ -s $peer ] || { say "N's weights did not arrive in 2 h"; exit 1; }
nice -n 10 $PY xw20.py mean $avg.part $own $peer >> $X/xw6.log 2>&1 && mv $avg.part $avg || { say "mean failed"; exit 1; }
[ -e $Q/avg_$s.f16.pt.md5 ] || { m=$(md5sum $avg | cut -c1-32); rsync --bwlimit=150000 --inplace $avg $Q/avg_$s.f16.pt && echo $m > $Q/avg_$s.f16.pt.md5; } || { say "publish failed"; exit 1; }
rm -f $own $peer; say "mean published md5 $(cat $Q/avg_$s.f16.pt.md5)"
