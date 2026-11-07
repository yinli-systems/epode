#!/bin/bash
# After v13 ends on this pod, use the free GPU at once: public-model evals first, then the v14 throughput bench.
# usage: auto14.sh <part> <parts> <parallel> "<bench cases>"
#   Waits for step_0020000.pt and for training to exit; on the pod that runs the final v13 eval, also waits for it.
R=/opt/keyframe-v12-20261106; cd "$R"
PART=$1; PARTS=$2; PAR=$3; CASES=$4
until [ -s runs13/main/step_0020000.pt ] && ! pgrep -f 'python train_text13.py' >/dev/null; do sleep 20; done
while pgrep -f kf13_eval.sh >/dev/null && [ ! -s runs13/eval/step_20000.json ]; do sleep 20; done
echo "START $(date -u +%H:%M:%S) baselines part $PART/$PARTS x$PAR"
bash run_baselines14.sh baselines14.txt $PAR $PART $PARTS
echo "BASELINES_DONE $(date -u +%H:%M:%S)"
[ -n "$CASES" ] && bash bench14.sh "$CASES"
echo "AUTO_DONE $(date -u +%H:%M:%S)"
