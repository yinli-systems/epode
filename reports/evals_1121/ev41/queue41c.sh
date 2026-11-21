#!/bin/bash
# finish the x14 lm-eval runs (x14a running, then x14m) and stop; s14000, a15000, s15000 and the
# a14000 gen rerun move to the next eval pod.
C=/opt/ev41/ckpt; L=/opt/ev41/run.log; say() { echo "$(date -u +%T) EV41 $*" >> $L; }
until [ -e /opt/ev41/res_x14a/DONE ] || [ -e /opt/ev41/res_x14a/PARTIAL ]; do sleep 30; done
n=x14m
[ "$(md5sum $C/$n.f16.pt | cut -c1-32)" = "$(cut -c1-32 $C/$n.f16.pt.md5)" ] && SHARED=1 bash /opt/ev41/eval41_score.sh $n $C/$n.f16.pt || say "md5 mismatch $n, skipped"
say QUEUE41C_DONE_X14
