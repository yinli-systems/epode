#!/bin/bash
# Back up every 4000-step 1B checkpoint (and the decay end) to /workspace with a SHA-256 read-back; a .verified marker
# is written only when the copy matches. Runs on worker 0's pod.
R=/opt/keyframe-v12-20261106; B=/workspace/keyframe_v12_20261106/ckpt14_1b; mkdir -p $B
for s in 4000 8000 12000 16000 19200 24000; do P=$(printf '%07d' $s); f=$R/runs14/1b/step_$P.pt
  until [ -s $f ]; do sleep 60; done; sleep 60
  a=$(sha256sum $f | cut -d' ' -f1); cp $f $B/step_$P.pt.part && mv $B/step_$P.pt.part $B/step_$P.pt
  b=$(sha256sum $B/step_$P.pt | cut -d' ' -f1)
  if [ "$a" = "$b" ]; then echo $a > $B/step_$P.pt.verified; echo "VERIFIED step_$P.pt $(date -u +%H:%M)"; else echo "MISMATCH step_$P.pt"; fi
done
