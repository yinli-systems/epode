#!/bin/bash
# Scores the stable3 anneal (8,000 -> 11,000) once it has finished; does not restart training (the next step is the
# decision). Candidates, scored with score_model.sh SHARED=1 (GPU shared with frame-studio / anatomy):
#   s11000   last checkpoint
#   an11     mean of 9,000 / 10,000 / 11,000 (1/3 each)
#   xa11     mxs 1/2 + an11 1/2          (the mxs / vx39 recipe: pre-anneal model 1/2 + anneal mean 1/2)
#   xa11b    mxs 2/3 + an11 1/3          (the xm6000b ratio)
#   xba11    xm6000b 1/2 + an11 1/2      (current best + anneal mean)
# Rows: /opt/t18ev/stable3_eval/summary.jsonl; log lines "S3ANN" in /opt/t18ev/stable3_eval/run.log.
R=/opt/keyframe-v12-20261106; E=/opt/t18ev; O=$E/stable3_eval; W=$O/weights; cd $R
PY=/opt/omni-tide-20261102/.venv/bin/python
say() { echo "$(date -u +%T) S3ANN $*" | tee -a $O/run.log; }
ck() { printf "runs7b/stable3/step_%07d.pt" $1; }
until grep -q "ANNEAL_DONE\|RUN_ANNEAL_GIVING_UP" logs/run_stable3.log && ! pgrep -f "python train_text13.py" >/dev/null; do sleep 60; done
grep -q RUN_ANNEAL_GIVING_UP logs/run_stable3.log && { say "anneal supervisor gave up; not scoring"; exit 1; }
say "anneal finished; exporting 9000 / 10000 / 11000"
for s in 9000 10000 11000; do
  f=$W/s$s.f16.pt
  [ -s $f ] || $PY - $(ck $s) $f <<'PYX'
import sys, torch
c = torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)
torch.save(dict(model={k: (v.half() if torch.is_floating_point(v) else v) for k, v in c['model'].items()}, step=c.get('step')), sys.argv[2])
PYX
done
M=$E/mid39_eval/weights/mxs.f16.pt; B=$W/xm6000b.f16.pt; A=$W/an11.f16.pt
[ -s $A ] || $PY $E/soup2728/soup3.py $A $W/s9000.f16.pt:1/3 $W/s10000.f16.pt:1/3 $W/s11000.f16.pt:1/3 >> $O/soup.log 2>&1 || { say "soup an11 failed"; exit 1; }
rm -f $W/s9000.f16.pt $W/s10000.f16.pt          # own exports; rebuildable from the training checkpoints
[ -s $W/xa11.f16.pt ]  || $PY $E/soup2728/soup3.py $W/xa11.f16.pt  $M:1/2 $A:1/2 >> $O/soup.log 2>&1
[ -s $W/xa11b.f16.pt ] || $PY $E/soup2728/soup3.py $W/xa11b.f16.pt $M:2/3 $A:1/3 >> $O/soup.log 2>&1
[ -s $W/xba11.f16.pt ] || $PY $E/soup2728/soup3.py $W/xba11.f16.pt $B:1/2 $A:1/2 >> $O/soup.log 2>&1
say "candidates built: $(cd $W && md5sum an11.f16.pt xa11.f16.pt xa11b.f16.pt xba11.f16.pt | cut -c1-8 | tr '\n' ' ')"
for n in s11000 an11 xa11 xa11b xba11; do SHARED=1 bash runs17/stable3/score_model.sh $n $W/$n.f16.pt; done
say ANNEAL_EVAL_DONE
