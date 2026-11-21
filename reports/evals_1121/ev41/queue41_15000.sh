#!/bin/bash
# eval pod: after the mxs control, score mid41 a14000 then s14000 (SHARED waves: GPU shared with another tenant).
# A model is scored only once its .md5 file (written from the Mac after the M-side md5) matches the file on disk.
C=/opt/ev41/ckpt; L=/opt/ev41/run.log; say() { echo "$(date -u +%T) EV41 $*" >> $L; }
until [ -e /opt/ev41/res_m41s14000/DONE ] || [ -e /opt/ev41/res_m41s14000/PARTIAL ]; do sleep 30; done
for n in m41a15000 m41s15000; do
  until [ -s $C/$n.f16.pt.md5 ]; do sleep 20; done
  [ "$(md5sum $C/$n.f16.pt | cut -c1-32)" = "$(cut -c1-32 $C/$n.f16.pt.md5)" ] || { say "md5 mismatch $n, skipped"; continue; }
  SHARED=1 bash /opt/ev41/eval41_score.sh $n $C/$n.f16.pt
done
say QUEUE41_DONE_15000
