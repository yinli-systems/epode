#!/bin/bash
# Pod A half of the A+N rejoin at solo checkpoint step S (pod N = worker 0, EUR-IS-1; pod A = worker 1, US-WA-2; both
# mount the same /workspace volume, the DiLoCo exchange stays there). Once step_S.pt is final: stop the solo trainer and
# its solo keeper, relaunch as worker 1 with a fresh outer loop from that checkpoint, and stage the checkpoint on
# /workspace (stage17 byte ranges) for N. The relaunched trainer waits in OuterSync17's start until N's start hash
# arrives (KF_START_SHA_ONLY: both resumed the same file, so only hashes cross), so round 0 starts together.
# usage: rejoin_a.sh <S> [extra env, e.g. KF_COMPILE_MODE=max-autotune-no-cudagraphs]
R=/opt/keyframe-v12-20261106; cd $R; S=$1; EXTRA=${2:-}; TAG=7b17n2; X=/workspace/keyframe_v12_20261106/xfer_n
PY=/opt/omni-tide-20261102/.venv/bin/python; CK=runs7b/main/step_$(printf %07d $S).pt
until [ -s $CK ]; do sleep 15; done                     # the final name appears only after the .tmp rename
pkill -f "train_text13.py.*runs7b/main"; for i in $(seq 60); do pgrep -f "train_text13.py.*runs7b/main" >/dev/null || break; sleep 2; done
pgrep -f "train_text13.py.*runs7b/main" >/dev/null && { pkill -9 -f "train_text13.py.*runs7b/main"; sleep 5; }
pkill -f "keep7b.py --run runs7b/main"                  # the solo keeper prunes without peer agreement; launch restarts it dual
NEWER=$(ls runs7b/main/step_*.pt | awk -F'step_|\\.pt' -v s=$S '$2+0 > s')
[ -n "$NEWER" ] && { echo "REJOIN_FAIL checkpoint newer than $S exists: $NEWER"; exit 1; }
echo "REJOIN_A_STOPPED $(date -u +%T) last $(grep '"loss"' runs7b/main/log.jsonl | tail -1 | cut -c1-70)"
for i in $(seq 30); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 10; done
env $EXTRA KF_WORKER=1 KF_LR=3e-3 KF_MIX_ENV=$R/mix7b65.env KF_OUTER_TAG=$TAG KF_OUTER_STATE=$R/runs7b/outer_state_$TAG \
    KF_START_SHA_ONLY=1 KF_SAVE_EVERY=1000 nohup bash launch_7b.sh stable >> logs/v17_7b.log 2>&1 &
echo "REJOIN_A_LAUNCHED $(date -u +%T) worker 1 $EXTRA"
$PY stage17.py pack --src $R/$CK --stage $X/ckpt_$S --chunk-gb 1.5 --jobs 16 | tail -1
echo "REJOIN_A_STAGED $(date -u +%T)"
