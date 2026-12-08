#!/bin/bash
# Join the running peer's training (sync v6, outer_sync18): ask it for an attach checkpoint, fetch it, start from it.
# The peer keeps training throughout: it saves a checkpoint of its live weights, starts a fresh outer loop from them
# and answers with the step, the checkpoint name and the hash of the start weights; its relay packs the checkpoint
# into the store. This worker's own older checkpoints are moved aside (runs7b/pre_attach_<nonce>/), never deleted.
# usage: attach18.sh <worker>      env: KF18_ROOT KF18_STORE KF18_RUN KF18_LAUNCH (trainer command) KF18_PAR
R=/opt/keyframe-v12-20261106; cd $R; W=$1; P=$((1 - W))
ROOT=${KF18_ROOT:-/opt/outer18}; STORE=${KF18_STORE:-/workspace/keyframe_v12_20261106/outer18}; RUN=${KF18_RUN:-$R/runs7b/main}
N=$(date +%s)$((RANDOM % 900 + 100)); mkdir -p $ROOT $RUN
echo "{\"nonce\": \"$N\", \"time\": $(date +%s)}" > $ROOT/attach_req_w$W.json.tmp && mv $ROOT/attach_req_w$W.json.tmp $ROOT/attach_req_w$W.json
echo "ATTACH_REQUESTED $(date -u +%T) worker $W nonce $N"
ACK=""
for i in $(seq 720); do
  ACK=$(python3 -c "
import json
d = json.load(open('$ROOT/attach_ack_w$P.json'))
print(d['step'], d['ckpt'], d['theta_sha']) if d.get('nonce') == '$N' else print('')" 2>/dev/null)
  [ -n "$ACK" ] && break; sleep 2.5
done
[ -n "$ACK" ] || { echo "ATTACH_NO_ACK $(date -u +%T): the peer did not answer in 30 min"; exit 3; }
set -- $ACK; S=$1; CK=$2; SHA=$3; echo "ATTACH_ACK $(date -u +%T) step $S ckpt $CK"
mkdir -p $RUN/../pre_attach_$N
for f in $RUN/step_*.pt $RUN/step_*.pt.outer17; do [ -e "$f" ] && [ "$(basename $f)" != "$CK" ] && mv "$f" $RUN/../pre_attach_$N/; done
rmdir $RUN/../pre_attach_$N 2>/dev/null
timeout ${KF18_UNPACK_TIMEOUT:-2700} python3 $R/stage17.py unpack --stage $STORE/ckpt_$N --dst $RUN/$CK --jobs ${KF18_PAR:-12} | tail -1   # a store that stops answering must not park this worker forever
[ -s $RUN/$CK ] || { echo "ATTACH_CKPT_FAIL $(date -u +%T)"; exit 4; }
echo "ATTACH_CKPT_OK $(date -u +%T)"
export KF_SYNC18=1 KF_ATTACH_NONCE=$N KF_ATTACH_SHA=$SHA KF_WORKER=$W KF_REELS_RESEED=1   # the peer's checkpoint carries the peer's data stream: draw on this worker's own
exec ${KF18_LAUNCH:-bash launch_7b.sh stable}
