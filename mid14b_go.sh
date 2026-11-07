#!/bin/bash
# Second mid-training stage: ship the OpenScience reels from A to B, then train both workers from the first stage's
# final weights with the second recipe. usage: mid14b_go.sh <A|B>
ME=$1; R=/opt/keyframe-v12-20261106; D=/opt/data14; W=/workspace/keyframe_v12_20261106; cd $R
if [ "$ME" = A ]; then
  for log in build_sci build_code; do
    until grep -qE 'SCI_DONE|CODE_DONE' $D/logs/$log.log; do grep -qE 'Traceback|SystemExit' $D/logs/$log.log && { echo "${log}_FAILED"; exit 1; }; sleep 15; done
  done
  grep -E '^(SCI|CODE) ' $D/logs/build_sci.log $D/logs/build_code.log | cut -c1-220
  (cd $D/reels && tar cf $W/reels14sci.tar.part sci_mmlu sci_mmlu_cf code_he && mv $W/reels14sci.tar.part $W/reels14sci2.tar)
  WID=1
else
  until [ -f $W/reels14sci2.tar ]; do sleep 15; done
  (cd $D/reels && tar xf $W/reels14sci2.tar)
  WID=0
fi
ls -la $D/reels/sci_mmlu $D/reels/sci_mmlu_cf $D/reels/code_he | grep u16
rm -f $R/runs14/mid2_outer_state*
until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 15; done
echo "MID2_START $(date -u +%H:%M:%S) worker $WID"
KF_WORKER=$WID KF_INIT=$R/runs14/mid/step_0001500.pt KF_OUT=runs14/mid2 KF_STEPS=1000 KF_LR=2.5e-4 KF_EMB_LR=5e-5 bash launch_mid14b.sh >> logs/mid14b.log 2>&1
echo "MID2_EXIT $? $(date -u +%H:%M:%S)"
