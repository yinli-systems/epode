#!/bin/bash
# Pod N half of the A+N rejoin at step S (see rejoin_a.sh): unpack A's checkpoint from /workspace while A still stages
# it (md5 per range, sha256 of the whole file), launch worker 0. From then on N checkpoints, saves outer state and backs
# up to /workspace exactly like A, so either pod resumes on its own.
# usage: rejoin_n.sh <S> [extra env]
R=/opt/keyframe-v12-20261106; cd $R; S=$1; EXTRA=${2:-}; TAG=7b17n2; X=/workspace/keyframe_v12_20261106/xfer_n
mkdir -p runs7b/main logs; CK=runs7b/main/step_$(printf %07d $S).pt
until grep -q XFER_N_DONE /opt/xfer_n.log 2>/dev/null; do sleep 15; done     # worker 0's data shard must be complete
tail -3 /opt/xfer_n.log | grep -q '"event": "unpack_done", "ok": true' || { echo "REJOIN_N_DATA_FAIL $(tail -2 /opt/xfer_n.log | cut -c1-200)"; exit 1; }
ls runs7b/main/step_*.pt 2>/dev/null | grep -v "$CK" | xargs -r rm -f     # only checkpoints copied from A live here
python3 /opt/stage17.py unpack --stage $X/ckpt_$S --dst $R/$CK --jobs 12 | tail -1
[ -s $CK ] || { echo "REJOIN_N_CKPT_FAIL $(date -u +%T)"; exit 1; }
echo "REJOIN_N_CKPT_OK $(date -u +%T)"
for i in $(seq 30); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 10; done
env $EXTRA KF_WORKER=0 KF_LR=3e-3 KF_MIX_ENV=$R/mix7b65.env KF_OUTER_TAG=$TAG KF_START_SHA_ONLY=1 KF_REELS_RESEED=1 \
    KF_OUTER_STATE=$R/runs7b/outer_state_$TAG KF_SAVE_EVERY=1000 nohup bash launch_7b.sh stable >> logs/v17_7b.log 2>&1 &
echo "REJOIN_N_LAUNCHED $(date -u +%T) worker 0 $EXTRA"
