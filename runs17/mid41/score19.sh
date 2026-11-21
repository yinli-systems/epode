#!/bin/bash
# PRO 6000 pod: Mid-2 step 19000. Copies s19000 / a19000 from /workspace (md5), builds x19q = x14m 1/2 + a19000 1/2 (the
# best recipe at step 18000, x18q), waits for the serving redo (REDO_DONE), then scores all three (eval41_score.sh,
# SHARED waves) under the GPU lock.
C=/opt/ev41/ckpt; L=/opt/ev41/run.log; X=/workspace/kf_eval41; say() { echo "$(date -u +%T) EV41 $*" >> $L; }
for n in m41s19000 m41a19000; do
  for i in $(seq 240); do [ -s $X/$n.f16.pt.md5 ] && break; sleep 30; done
  cp $X/$n.f16.pt $C/$n.f16.pt.part && mv $C/$n.f16.pt.part $C/$n.f16.pt && g=$(md5sum $C/$n.f16.pt | cut -c1-32) && [ "$g" = "$(cut -c1-32 $X/$n.f16.pt.md5)" ] && echo $g > $C/$n.f16.pt.md5 && say "copied $n ${g:0:12}" || { say "COPY/MD5 FAIL $n"; exit 1; }
done
CUDA_VISIBLE_DEVICES= PYTHONPATH=/opt/keyframe-v12-20261106 /opt/ev/venv/bin/python /opt/t18ev/soup2728/soup3.py $C/x19q.f16.pt $C/x14m.f16.pt:1/2 $C/m41a19000.f16.pt:1/2 > /opt/ev41/merge19.log 2>&1 || { say "merge19 FAIL"; exit 1; }
md5sum $C/x19q.f16.pt | cut -c1-32 > $C/x19q.f16.pt.md5; say "built x19q $(cut -c1-12 $C/x19q.f16.pt.md5)"
until grep -q REDO_DONE /opt/ev41/small/serve_redo.out 2>/dev/null; do sleep 30; done
cat > /opt/ev41/score19_inner.sh <<'IN'
for n in m41s19000 m41a19000 x19q; do SHARED=1 bash /opt/keyframe-v12-20261106/runs17/mid41/eval41_score.sh $n /opt/ev41/ckpt/$n.f16.pt; done
echo "$(date -u +%T) EV41 SCORE19_DONE" >> /opt/ev41/run.log
IN
bash /opt/t18/fm/lockrun_v3.sh /opt/ev41/score19_inner.log /opt/ev41/score19_inner.sh
