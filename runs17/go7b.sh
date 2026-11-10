#!/bin/bash
# Launch Epode Saga 7B on this pod once everything is ready; run on both pods (B: go7b.sh 0, A: go7b.sh 1).
#   1. this pod's 65K build is done (BUILD_DONE) and the smoke test finished
#   2. the LR decision exists: /workspace/.../outer/go7b.lr  (one number, written by hand after the LR checks)
#   3. both pods publish their pool sizes; each computes the 4-epoch-capped mix from the smaller pool of the two
#      (deterministic), and the two mix files must have the same md5
#   4. this pod's GPU is freed of our own eval jobs (lm-eval competitor runs), then both workers start within seconds
R=/opt/keyframe-v12-20261106; cd $R; W=$1; D=/workspace/keyframe_v12_20261106/outer; PY=/opt/omni-tide-20261102/.venv/bin/python
until grep -q BUILD_DONE /opt/data17/rebuild_build.log; do grep -q Traceback /opt/data17/rebuild_build.log && { echo GO_FAIL build; exit 1; }; sleep 60; done
until grep -qE "SMOKE_DONE|SMOKE_FAIL" runs17/smoke7b.out 2>/dev/null; do sleep 30; done
until [ -s $D/go7b.lr ]; do sleep 30; done; LR=$(cat $D/go7b.lr | tr -d ' \n')
$PY epochs17.py --root /opt/data17/reels65 --env mix7b.env --dump $D/pools_w$W.json > /dev/null
O=$((1 - W)); until [ -s $D/pools_w$O.json ]; do sleep 15; done
$PY epochs17.py --root /opt/data17/reels65 --env mix7b.env --pools $D/pools_w$O.json --fix 4 --out mix7b65.env > runs17/go7b_epochs.txt
grep -q MISSING runs17/go7b_epochs.txt && { echo GO_FAIL missing domain; grep MISSING runs17/go7b_epochs.txt; exit 1; }
md5sum mix7b65.env | cut -d' ' -f1 > $D/mix_w$W.md5
until [ -s $D/mix_w$O.md5 ]; do sleep 10; done
[ "$(cat $D/mix_w0.md5)" = "$(cat $D/mix_w1.md5)" ] || { echo GO_FAIL mix differs between pods; exit 1; }
pkill -f "runs17/queue_comp"; pkill -f "runs17/comp17.sh"; sleep 2; pkill -f "lm_eval"; sleep 20; pkill -f "lm_eval"; sleep 5
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo GO_FAIL GPU busy; nvidia-smi --query-compute-apps=pid,process_name --format=csv; exit 1; }
touch $D/go7b_ready_w$W; until [ -e $D/go7b_ready_w0 ] && [ -e $D/go7b_ready_w1 ]; do sleep 2; done
echo "GO_LAUNCH $(date -u +%FT%TZ) worker $W lr $LR mix $(cat $D/mix_w$W.md5)"
KF_WORKER=$W KF_LR=$LR KF_MIX_ENV=$R/mix7b65.env nohup bash launch_7b.sh stable >> logs/v17_7b.log 2>&1 &
sleep 600; grep '"loss"' runs7b/main/log.jsonl | tail -2 | cut -c1-200; grep -c Traceback logs/v17_7b.log
