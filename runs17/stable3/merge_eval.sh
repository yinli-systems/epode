#!/bin/bash
# 2026-11-19: equal-weight merge of the stable3 mean a6000 with the best model mxs (the mxs recipe: pre model 1/2 + newer
# mean 1/2), scored with score_model.sh. No training. GPU shared with frame-studio / FlashVSR -> SHARED=1 (two waves).
R=/opt/keyframe-v12-20261106; E=/opt/t18ev; O=$E/stable3_eval; W=$O/weights; cd $R
PY=/opt/omni-tide-20261102/.venv/bin/python
say() { echo "$(date -u +%T) S3MERGE $*" | tee -a $O/run.log; }
pgrep -f "python train_text13.py" >/dev/null && { say "trainer running; not scoring"; exit 1; }
M=$E/mid39_eval/weights/mxs.f16.pt; A=$W/a6000.f16.pt; X=$W/xm6000.f16.pt
[ -s $X ] || $PY $E/soup2728/soup3.py $X $M:1/2 $A:1/2 >> $O/soup.log 2>&1 || { say "soup failed"; exit 1; }
say "xm6000 = mxs 1/2 + a6000 1/2 ($(md5sum $X | cut -c1-8))"
SHARED=1 bash runs17/stable3/score_model.sh xm6000 $X
say MERGE_EVAL_DONE
