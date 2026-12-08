#!/bin/bash
# PRO 6000 pod: x15m37 = Saga v1 (mxs) 3/10 + a15000 7/10, then the full lm-eval suite (eval41_score.sh, SHARED waves).
C=/opt/ev41/ckpt; L=/opt/ev41/run.log; say() { echo "$(date -u +%T) EV41 $*" >> $L; }
S=/workspace/kf_eval28/soups/mxs.f16.pt; D=$C/mxs.f16.pt
[ -s $D.md5 ] || { cp $S $D.part && mv $D.part $D && g=$(md5sum $D | cut -c1-32) && [ "$g" = "$(cut -c1-32 $S.md5)" ] && echo $g > $D.md5 && say "copied mxs ${g:0:12}" || { say "COPY/MD5 FAIL mxs"; exit 1; }; }
[ "$(md5sum $C/m41a15000.f16.pt | cut -c1-32)" = "$(cut -c1-32 $C/m41a15000.f16.pt.md5)" ] || { say "md5 mismatch m41a15000"; exit 1; }
PYTHONPATH=/opt/keyframe-v12-20261106 /opt/ev/venv/bin/python /opt/t18ev/soup2728/soup3.py $C/x15m37.f16.pt $D:3/10 $C/m41a15000.f16.pt:7/10 > /opt/ev41/merge37.log 2>&1 || { say "merge37 FAIL"; exit 1; }
md5sum $C/x15m37.f16.pt | cut -c1-32 > $C/x15m37.f16.pt.md5; say "built x15m37 $(cut -c1-12 $C/x15m37.f16.pt.md5)"
SHARED=1 bash /opt/keyframe-v12-20261106/runs17/mid41/eval41_score.sh x15m37 $C/x15m37.f16.pt
say MERGE37_DONE
