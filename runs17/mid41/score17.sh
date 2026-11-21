#!/bin/bash
# PRO 6000 pod: Mid-2 step 17000. Copies s17000 / a17000 from /workspace (md5), builds x17m37 = Saga v1 (mxs) 3/10 +
# a17000 7/10, waits for the 30/70 step-15000 merge scoring to end, then scores all three (eval41_score.sh, SHARED waves).
C=/opt/ev41/ckpt; L=/opt/ev41/run.log; X=/workspace/kf_eval41; say() { echo "$(date -u +%T) EV41 $*" >> $L; }
for n in m41s17000 m41a17000; do
  for i in $(seq 120); do [ -s $X/$n.f16.pt.md5 ] && break; sleep 30; done
  cp $X/$n.f16.pt $C/$n.f16.pt.part && mv $C/$n.f16.pt.part $C/$n.f16.pt && g=$(md5sum $C/$n.f16.pt | cut -c1-32) && [ "$g" = "$(cut -c1-32 $X/$n.f16.pt.md5)" ] && echo $g > $C/$n.f16.pt.md5 && say "copied $n ${g:0:12}" || { say "COPY/MD5 FAIL $n"; exit 1; }
done
PYTHONPATH=/opt/keyframe-v12-20261106 /opt/ev/venv/bin/python /opt/t18ev/soup2728/soup3.py $C/x17m37.f16.pt $C/mxs.f16.pt:3/10 $C/m41a17000.f16.pt:7/10 > /opt/ev41/merge17.log 2>&1 || { say "merge17 FAIL"; exit 1; }
md5sum $C/x17m37.f16.pt | cut -c1-32 > $C/x17m37.f16.pt.md5; say "built x17m37 $(cut -c1-12 $C/x17m37.f16.pt.md5)"
until grep -q MERGE37_DONE $L; do sleep 30; done
for n in m41s17000 m41a17000 x17m37; do SHARED=1 bash /opt/keyframe-v12-20261106/runs17/mid41/eval41_score.sh $n $C/$n.f16.pt; done
say SCORE17_DONE
