#!/bin/bash
# Coordinated restart of the dual 7B run (pod N = worker 0, pod A = worker 1, exchange tag 7b17n2) at a checkpoint step
# both workers saved together with their outer state (KF_SAVE_EVERY=1000), relaunching with extra env, e.g. KF_OPT17=2.
# Both pods: wait for this pod's checkpoint + .outer17 sidecar + outer state, meet at a /workspace barrier, stop, meet
# again, relaunch; the resume loads the outer state and re-runs that step's round (byte-identical exchange files).
# Safety net: if the relaunched trainer dies before 30 steps past the checkpoint, relaunch once without the extra env.
# usage: restart17n.sh <worker> <step> "ENV=val ..."        (run on both pods; "-" for no extra env)
R=/opt/keyframe-v12-20261106; cd $R; W=$1; S=$2; EXTRA=$3; [ "$EXTRA" = - ] && EXTRA=""
TAG=7b17n2; D=/workspace/keyframe_v12_20261106/outer/restart17n_$S; mkdir -p $D
CK=runs7b/main/step_$(printf %07d $S).pt; ST=runs7b/outer_state_$TAG/state17_w${W}_s$(printf %08d $S)/meta.json
BASE="KF_WORKER=$W KF_LR=3e-3 KF_MIX_ENV=$R/mix7b65.env KF_OUTER_TAG=$TAG KF_OUTER_STATE=$R/runs7b/outer_state_$TAG KF_SAVE_EVERY=1000"
until [ -s $CK ] && [ -e $CK.outer17 ] && [ -s $ST ]; do sleep 15; done
echo "RESTART_READY $(date -u +%T) step $S worker $W"; touch $D/ready_w$W
until [ -e $D/ready_w0 ] && [ -e $D/ready_w1 ]; do sleep 3; done
pkill -f "train_text13.py.*runs7b/main"; for i in $(seq 60); do pgrep -f "train_text13.py.*runs7b/main" >/dev/null || break; sleep 2; done
pgrep -f "train_text13.py.*runs7b/main" >/dev/null && { pkill -9 -f "train_text13.py.*runs7b/main"; sleep 5; }
NEWER=$(ls runs7b/main/step_*.pt | awk -F'step_|\\.pt' -v s=$S '$2+0 > s')
[ -n "$NEWER" ] && { echo "RESTART_FAIL checkpoint newer than $S exists: $NEWER"; exit 1; }
echo "RESTART_STOPPED $(date -u +%T) last $(grep '"loss"' runs7b/main/log.jsonl | tail -1 | cut -c1-70)"; touch $D/stopped_w$W
until [ -e $D/stopped_w0 ] && [ -e $D/stopped_w1 ]; do sleep 2; done
for i in $(seq 30); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "RESTART_FAIL GPU busy"; exit 1; }
echo "RESTART_LAUNCH $(date -u +%T) $EXTRA"
env $BASE $EXTRA nohup bash launch_7b.sh stable >> logs/v17_7b.log 2>&1 &
L0=$(grep -c . logs/v17_7b.log)
for i in $(seq 720); do
  sleep 10
  last=$(grep '"loss"' runs7b/main/log.jsonl | tail -1 | python3 -c "import sys,json; print(json.loads(sys.stdin.read())['step'])" 2>/dev/null || echo 0)
  [ "$last" -ge $((S + 30)) ] && { echo "RESTART_OK $(date -u +%T) step $last $(grep '"loss"' runs7b/main/log.jsonl | tail -1 | cut -c1-140)"; exit 0; }
  if ! pgrep -f "train_text13.py.*runs7b/main" >/dev/null && ! pgrep -f "bash launch_7b.sh" >/dev/null; then
    echo "RESTART_TRAINER_DIED $(date -u +%T): $(tail -n +$L0 logs/v17_7b.log | grep -E 'Error|Traceback|SystemExit' | tail -2 | cut -c1-220)"
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || sleep 30
    env $BASE nohup bash launch_7b.sh stable >> logs/v17_7b.log 2>&1 &
    echo "RESTART_FALLBACK_LAUNCHED without extra env"; exit 2
  fi
done
echo "RESTART_TIMEOUT no progress in 2 h"
