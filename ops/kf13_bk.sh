#!/bin/bash
# Copy every 1000-step checkpoint and worker-0 state to /workspace, then read back and compare SHA-256 before marking it verified.
R=/opt/keyframe-v12-20261106; W=/workspace/keyframe_v12_20261106/ckpt13; mkdir -p $W; cd $R
while true; do
  for f in runs13/main/step_*.pt; do [ -e "$f" ] || continue; b=$(basename $f); n=$((10#$(echo $b | tr -dc 0-9))); [ $((n % 1000)) -eq 0 ] || continue
    [ -s $W/$b.verified ] && continue
    sleep 25; cp $f $W/$b; sync
    a=$(sha256sum $f | cut -c1-64); c=$(sha256sum $W/$b | cut -c1-64)
    if [ "$a" = "$c" ]; then echo $a > $W/$b.verified; echo VERIFIED $b $(date -u +%H:%M); else echo MISMATCH $b; fi
    q=$(printf '%08d' $n); [ -e runs13/outer_state/state_w0_s$q.pt ] && cp runs13/outer_state/state_w0_s$q.pt $W/
  done; sleep 120
done
