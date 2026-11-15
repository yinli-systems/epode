#!/bin/bash
# New eval pod, 2026-11-15: v_3132 = mean of the 31,000 and 32,000 two-worker means (the first two mix-v9 checkpoints),
# 1/2 each (soup3.py, fp16 like every other average), then the full suite exactly as for v_a / v_b (evalpod_avg8.sh,
# KF_ONCE, pseudo step 27900, hard link). Log /opt/t18/soup2728/soup5.log (lines SOUP3132).
D=/opt/t18/soup2728; X=/opt/t18/xw23; Q=/workspace/kf_eval28/avg8q; R=/opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python
say() { echo "$(date -u +%T) SOUP3132 $*" >> $D/soup5.log; }
mkdir -p $D $X; cd $R || exit 1
for s in 31000 32000; do f=$X/avg_$s.f16.pt; m=$(cat $Q/avg_$s.f16.pt.md5)
  [ "$(md5sum < $f 2>/dev/null | cut -c1-32)" = "$m" ] || { cp $Q/avg_$s.f16.pt $f.part && mv $f.part $f; }
  [ "$(md5sum < $f | cut -c1-32)" = "$m" ] || { say "$s md5 MISMATCH"; exit 1; }; done
[ -s $D/v_3132.f16.pt ] || $PY $D/soup3.py $D/v_3132.f16.pt $X/avg_31000.f16.pt:1/2 $X/avg_32000.f16.pt:1/2 > $D/build_v_3132.log 2>&1
say "built v_3132 $(grep -a SOUP3_OK $D/build_v_3132.log | cut -c1-120)"
grep -q SOUP3_OK $D/build_v_3132.log || exit 1
q=$D/q_v_3132; mkdir -p $q; ln -f $D/v_3132.f16.pt $D/avg_27900.f16.pt; md5sum < $D/v_3132.f16.pt | cut -c1-32 > $q/avg_27900.f16.pt.md5
cd /opt/t18 && KF_Q=$q KF_L=$D KF_O=$D/full_v_3132 KF_ONCE=1 bash /opt/t18/evalpod_avg8.sh 27900 27900 >> $D/full_v_3132.log 2>&1
say "full v_3132 rc=$? $(tail -1 $D/full_v_3132/summary.jsonl 2>/dev/null)"
