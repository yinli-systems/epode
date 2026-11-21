#!/bin/bash
# lm-eval queue after a14000: x14a, x14m, s14000 (x14m added 2026-11-21 09:50)
C=/opt/ev41/ckpt; L=/opt/ev41/run.log; say() { echo "$(date -u +%T) EV41 $*" >> $L; }
until [ -e /opt/ev41/res_m41a14000/DONE ]; do sleep 30; done
for n in x14a x14m m41s14000; do
  [ "$(md5sum $C/$n.f16.pt | cut -c1-32)" = "$(cut -c1-32 $C/$n.f16.pt.md5)" ] || { say "md5 mismatch $n, skipped"; continue; }
  SHARED=1 bash /opt/ev41/eval41_score.sh $n $C/$n.f16.pt
done
say QUEUE41_DONE
