#!/bin/bash
# PRO 6000 pod: Mid-2 step 18000. Copies s18000 / a18000 from /workspace (md5), builds x18m37 = Saga v1 (mxs) 3/10 +
# a18000 7/10, waits for the vLLM serving rerun to end (RERUN_DONE), then scores all three (eval41_score.sh, SHARED waves)
# under the GPU lock (lockrun_v3.sh), so scoring never overlaps a serving benchmark.
C=/opt/ev41/ckpt; L=/opt/ev41/run.log; X=/workspace/kf_eval41; say() { echo "$(date -u +%T) EV41 $*" >> $L; }
for n in m41s18000 m41a18000; do
  for i in $(seq 240); do [ -s $X/$n.f16.pt.md5 ] && break; sleep 30; done
  cp $X/$n.f16.pt $C/$n.f16.pt.part && mv $C/$n.f16.pt.part $C/$n.f16.pt && g=$(md5sum $C/$n.f16.pt | cut -c1-32) && [ "$g" = "$(cut -c1-32 $X/$n.f16.pt.md5)" ] && echo $g > $C/$n.f16.pt.md5 && say "copied $n ${g:0:12}" || { say "COPY/MD5 FAIL $n"; exit 1; }
done
PYTHONPATH=/opt/keyframe-v12-20261106 /opt/ev/venv/bin/python /opt/t18ev/soup2728/soup3.py $C/x18m37.f16.pt $C/mxs.f16.pt:3/10 $C/m41a18000.f16.pt:7/10 > /opt/ev41/merge18.log 2>&1 || { say "merge18 FAIL"; exit 1; }
md5sum $C/x18m37.f16.pt | cut -c1-32 > $C/x18m37.f16.pt.md5; say "built x18m37 $(cut -c1-12 $C/x18m37.f16.pt.md5)"
until grep -q RERUN_DONE /opt/ev41/small/rerun_vllm.out 2>/dev/null; do sleep 30; done
cat > /opt/ev41/score18_inner.sh <<'IN'
for n in m41s18000 m41a18000 x18m37; do SHARED=1 bash /opt/keyframe-v12-20261106/runs17/mid41/eval41_score.sh $n /opt/ev41/ckpt/$n.f16.pt; done
echo "$(date -u +%T) EV41 SCORE18_DONE" >> /opt/ev41/run.log
IN
bash /opt/t18/fm/lockrun_v3.sh /opt/ev41/score18_inner.log /opt/ev41/score18_inner.sh
