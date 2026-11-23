#!/bin/bash
# Pod M (read-only on the trainer's checkpoints): s23000 and a23000 (mean of 21000, 22000, 23000) with export41.py into a
# local temp dir, then to /workspace/kf_eval41 with md5 read-back; the local temp files are removed afterwards.
R=/opt/keyframe-v12-20261106; D=$R/runs7b/mid41; T=/opt/t18/exp23; X=/workspace/kf_eval41; mkdir -p $T
cd $R && nice -n 19 /opt/omni-tide-20261102/.venv/bin/python runs17/mid41/export41.py $T 23000 $D/step_0023000.pt $D/step_0022000.pt $D/step_0021000.pt || { echo EXPORT23_FAIL; exit 1; }
for n in s a; do f=$T/${n}23000.f16.pt; g=$(md5sum $f | cut -c1-32); cp $f $X/m41${n}23000.f16.pt.part && mv $X/m41${n}23000.f16.pt.part $X/m41${n}23000.f16.pt
  [ "$(md5sum $X/m41${n}23000.f16.pt | cut -c1-32)" = "$g" ] && echo $g > $X/m41${n}23000.f16.pt.md5 && echo "EXPORT23 m41${n}23000 ${g:0:12}" || echo "EXPORT23 MD5_BAD $n"
done
rm -f $T/s23000.f16.pt $T/a23000.f16.pt; rmdir $T 2>/dev/null; echo EXPORT23_DONE
