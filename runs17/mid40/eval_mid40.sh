#!/bin/bash
# Scores mid40 when it has finished (no training restart). Candidates, score_model.sh SHARED=1:
#   m1500  last checkpoint            mm40  mean of 1000 / 1250 / 1500
#   xm40   xa11 1/2 + mm40 1/2        (the mxs recipe: pre-mid model 1/2 + mid mean 1/2)
#   xm40b  xa11 2/3 + mm40 1/3        xbm40  xba11 1/2 + mm40 1/2
R=/opt/keyframe-v12-20261106; E=/opt/t18ev; O=$E/stable3_eval; W=$O/weights; cd $R
PY=/opt/omni-tide-20261102/.venv/bin/python
say() { echo "$(date -u +%T) MID40EV $*" | tee -a $O/run.log; }
until grep -q "MID40_DONE\|RUN_MID40_GIVING_UP" logs/run_mid40.log && ! pgrep -f "python train_text13.py" >/dev/null; do sleep 60; done
grep -q RUN_MID40_GIVING_UP logs/run_mid40.log && { say "mid40 supervisor gave up; not scoring"; exit 1; }
say "mid40 finished; exporting 1000 / 1250 / 1500"
for s in 1000 1250 1500; do
  f=$W/m40_$s.f16.pt; c=$(printf "runs7b/mid40/step_%07d.pt" $s)
  [ -s $f ] || $PY - $c $f <<'PYX'
import sys, torch
c = torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)
torch.save(dict(model={k: (v.half() if torch.is_floating_point(v) else v) for k, v in c['model'].items()}, step=c.get('step')), sys.argv[2])
PYX
done
mv $W/m40_1500.f16.pt $W/m1500.f16.pt 2>/dev/null
A=$W/xa11.f16.pt; B=$W/xba11.f16.pt; M=$W/mm40.f16.pt
[ -s $M ] || $PY $E/soup2728/soup3.py $M $W/m40_1000.f16.pt:1/3 $W/m40_1250.f16.pt:1/3 $W/m1500.f16.pt:1/3 >> $O/soup.log 2>&1 || { say "soup mm40 failed"; exit 1; }
rm -f $W/m40_1000.f16.pt $W/m40_1250.f16.pt
[ -s $W/xm40.f16.pt ]  || $PY $E/soup2728/soup3.py $W/xm40.f16.pt  $A:1/2 $M:1/2 >> $O/soup.log 2>&1
[ -s $W/xm40b.f16.pt ] || $PY $E/soup2728/soup3.py $W/xm40b.f16.pt $A:2/3 $M:1/3 >> $O/soup.log 2>&1
[ -s $W/xbm40.f16.pt ] || $PY $E/soup2728/soup3.py $W/xbm40.f16.pt $B:1/2 $M:1/2 >> $O/soup.log 2>&1
say "candidates built"
for n in m1500 mm40 xm40 xm40b xbm40; do SHARED=1 bash runs17/stable3/score_model.sh $n $W/$n.f16.pt; done
say MID40_EVAL_DONE
