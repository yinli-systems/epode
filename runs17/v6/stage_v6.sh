#!/bin/bash
# Run on a STOPPED pod (refuses otherwise): install the trainer that reads KF_OUTER_LR / KF_OUTER_MOM, write run18_v6.sh
# (= run18_v5.sh + outer step 0.7 with momentum 0.5: steady gain 1.4, 1.05 right after a restart; was 7.0 / 1.33), and
# on worker 0 put the averaged start checkpoint in place. Nothing is deleted: the checkpoints of the abandoned branch are
# moved to runs7b/abandoned_<stamp>/.
# usage: stage_v6.sh <worker 0|1> [<start checkpoint built by make_start21.py>]
W=$1; START=${2:-}; R=/opt/keyframe-v12-20261106; S=/opt/t18/stage_v6; cd $R || exit 1
ps -eo args | grep -E "train_text13\.py|runs17/run18" | grep -v grep | grep -q . && { echo "REFUSED: trainer or supervisor still running"; exit 1; }
python3 -c "import ast; ast.parse(open('$S/train_text13.py').read())" || { echo "REFUSED: staged trainer does not parse"; exit 1; }
[ -e train_text13.py.pre_v6 ] || cp -p train_text13.py train_text13.py.pre_v6
cp $S/train_text13.py train_text13.py.new && mv train_text13.py.new train_text13.py
sed -e 's/KF_SYNC18=1 KF_WORKER=\$W /KF_SYNC18=1 KF_WORKER=$W KF_OUTER_LR=0.7 KF_OUTER_MOM=0.5 /' \
    -e '2s/.*/# From the restart of 2026-11-13: outer Nesterov step 0.7 with momentum 0.5 (steady gain 1.4; was momentum 0.9, gain 7, which amplified step noise and was reset by every restart). Sync every 50 steps, overlap 12, mix v4 and the LR schedule unchanged./' runs17/run18_v5.sh > runs17/run18_v6.sh
bash -n runs17/run18_v6.sh && grep -c "KF_OUTER_LR=0.7 KF_OUTER_MOM=0.5" runs17/run18_v6.sh || { echo "REFUSED: run18_v6.sh"; exit 1; }
cp $S/avg8_watch5.sh runs17/avg8_watch5.sh; cp $S/xw_send.sh /opt/t18/xw_send.sh
if [ "$W" = 0 ]; then
  [ -s "$START" ] || { echo "REFUSED: no start checkpoint $START"; exit 1; }
  ST=$(python3 -c "import sys, re; print(int(re.search(r'step_(\d+)\.pt', sys.argv[1]).group(1)))" "$START")
  A=runs7b/abandoned_$(date -u +%Y%m%dT%H%M%S); mkdir -p $A
  for f in runs7b/main/step_*.pt; do s=$((10#$(basename $f .pt | sed 's/step_//'))); [ $s -ge $ST ] && mv $f $A/; done
  mv "$START" runs7b/main/$(basename "$START")
  echo "start checkpoint in place: $(ls runs7b/main/*.pt | tr '\n' ' ') | moved to $A: $(ls $A | tr '\n' ' ')"
fi
echo STAGE_V6_DONE worker $W
