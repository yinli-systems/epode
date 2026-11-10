#!/bin/bash
# Coordinated restart of both 7B workers at a checkpoint step (default 1000), relaunching with extra env (e.g.
# KF_COMPILE_MODE=max-autotune-no-cudagraphs). Both pods: wait until this pod's checkpoint AND its outer state exist,
# meet at a /workspace barrier, stop the trainer, meet again, relaunch together; the resume re-runs that step's round.
# With EXTRA=PAUSE both pods stop and wait: kernel work runs on the free GPUs, then writing the relaunch env into
# $D/go (e.g. "KF_COMPILE_MODE=max-autotune-no-cudagraphs", or "-" for none) resumes both.
# usage: restart7b.sh <worker> <step> "ENV=val ..." | PAUSE     (run on both pods)
R=/opt/keyframe-v12-20261106; cd $R; W=$1; S=$2; EXTRA=$3; D=/workspace/keyframe_v12_20261106/outer/restart_$S
mkdir -p $D; CK=runs7b/main/step_$(printf %07d $S).pt; ST=runs7b/outer_state/state17_w${W}_s$(printf %08d $S)/meta.json
until [ -s $CK ] && [ -e $CK.outer17 ] && [ -s $ST ]; do sleep 20; done
echo "RESTART_READY $(date -u +%T) step $S"; touch $D/ready_w$W
until [ -e $D/ready_w0 ] && [ -e $D/ready_w1 ]; do sleep 5; done
pkill -f "train_text13.py.*runs7b/main"; for i in $(seq 60); do pgrep -f "train_text13.py.*runs7b/main" >/dev/null || break; sleep 2; done
pgrep -f "train_text13.py.*runs7b/main" >/dev/null && { pkill -9 -f "train_text13.py.*runs7b/main"; sleep 5; }
echo "RESTART_STOPPED $(date -u +%T) last $(grep '"loss"' runs7b/main/log.jsonl | tail -1 | cut -c1-60)"; touch $D/stopped_w$W
until [ -e $D/stopped_w0 ] && [ -e $D/stopped_w1 ]; do sleep 2; done
if [ "$EXTRA" = PAUSE ]; then
  echo "PAUSED $(date -u +%T): GPU free for kernel work; write the relaunch env to $D/go"
  until [ -s $D/go ]; do sleep 10; done; EXTRA=$(cat $D/go); [ "$EXTRA" = - ] && EXTRA=""
  until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do echo "waiting for the GPU to be free"; sleep 15; done
fi
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo RESTART_FAIL GPU busy; exit 1; }
echo "RESTART_LAUNCH $(date -u +%T) $EXTRA"
env $EXTRA KF_WORKER=$W KF_LR=$(cat /workspace/keyframe_v12_20261106/outer/go7b.lr) KF_MIX_ENV=$R/mix7b65.env nohup bash launch_7b.sh stable >> logs/v17_7b.log 2>&1 &
# safety net: if the relaunched trainer dies before training 30 steps past the checkpoint (e.g. autotune OOM or a compile
# failure), relaunch once without the extra env so the run never stays down
L0=$(grep -c . logs/v17_7b.log)
for i in $(seq 720); do
  sleep 10
  last=$(grep '"loss"' runs7b/main/log.jsonl | tail -1 | python3 -c "import sys,json; print(json.loads(sys.stdin.read())['step'])" 2>/dev/null || echo 0)
  [ "$last" -ge $((S + 30)) ] && { echo "RESTART_OK $(date -u +%T) step $last $(grep '"loss"' runs7b/main/log.jsonl | tail -1 | cut -c1-120)"; exit 0; }
  if ! pgrep -f "train_text13.py.*runs7b/main" >/dev/null && ! pgrep -f "launch_7b.sh" >/dev/null; then
    echo "RESTART_TRAINER_DIED $(date -u +%T): $(tail -n +$L0 logs/v17_7b.log | grep -E 'Error|Traceback' | tail -2 | cut -c1-200)"
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || sleep 30
    KF_WORKER=$W KF_LR=$(cat /workspace/keyframe_v12_20261106/outer/go7b.lr) KF_MIX_ENV=$R/mix7b65.env nohup bash launch_7b.sh stable >> logs/v17_7b.log 2>&1 &
    echo "RESTART_FALLBACK_LAUNCHED default compile mode"; exit 2
  fi
done
echo "RESTART_TIMEOUT no progress in 2 h"
