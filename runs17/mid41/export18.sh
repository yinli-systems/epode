#!/bin/bash
# Pod M (read-only on the trainer's checkpoints): s18000 and a18000 (mean of 16000, 17000, 18000) with export41.py into a
# local temp dir, then to /workspace/kf_eval41 with md5 read-back; the local temp files are removed afterwards.
R=/opt/keyframe-v12-20261106; D=$R/runs7b/mid41; T=/opt/t18/exp18; X=/workspace/kf_eval41; mkdir -p $T
cd $R && nice -n 19 /opt/omni-tide-20261102/.venv/bin/python runs17/mid41/export41.py $T 18000 $D/step_0018000.pt $D/step_0017000.pt $D/step_0016000.pt || { echo EXPORT18_FAIL; exit 1; }
for n in s a; do f=$T/${n}18000.f16.pt; g=$(md5sum $f | cut -c1-32); cp $f $X/m41${n}18000.f16.pt.part && mv $X/m41${n}18000.f16.pt.part $X/m41${n}18000.f16.pt
  [ "$(md5sum $X/m41${n}18000.f16.pt | cut -c1-32)" = "$g" ] && echo $g > $X/m41${n}18000.f16.pt.md5 && echo "EXPORT18 m41${n}18000 ${g:0:12}" || echo "EXPORT18 MD5_BAD $n"
done
rm -f $T/s18000.f16.pt $T/a18000.f16.pt; rmdir $T 2>/dev/null; echo EXPORT18_DONE
