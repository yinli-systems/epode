#!/bin/bash
# Eval pod, 2026-11-14. Weight-space edits of the two-worker means, screened on
# held-out signals only (clean BPB + dev splits, screen.py) so that no reported test split is used to choose; the winner
# then gets the full suite. Edits (soup3.py, weights sum to 1):
#   v_eq3   soup6 (21,500..26,000, six steps) 1/3 + step 27,000 1/3 + step 28,000 1/3
#   v_8ck   soup6 3/4 + 27,000 1/8 + 28,000 1/8   (uniform over eight steps 21,500..28,000)
#   v_ex05  28,000 3/2 - 27,000 1/2               (extrapolation along the last 1,000 steps)
# References: r_28000 (single step), r_soup2 (27,000 + 28,000, also scored in full), r_soup6.
# GPU: one model per /opt/t18/gpu.lock hold, after the full eval of the 27,000 + 28,000 soup, yielding to our pending
# checkpoints like the other jobs. Results: /opt/t18/soup2728/screen.jsonl
D=/opt/t18/soup2728; X=/opt/t18/xw23; R=/opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python
VC=$D/valclean; W=/workspace/kf_eval28/scripts28/valclean18; cd $R || exit 1
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export EPODE_MOE_GROUPED=1
say() { echo "$(date -u +%T) SCREEN $*"; }
pending() { local s n; for s in $(seq 27000 1000 71000); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
gpu() { while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; while pgrep -f 'fulleval7b.py --ckpt' > /dev/null; do sleep 60; done; "$@" ) 9> /opt/t18/gpu.lock
  rc=$?; [ $rc = 75 ] || return $rc; sleep 5; done; }
# held-out text (copied from pod M's /opt/data17 through the shared volume; md5 list made on M)
if [ ! -e $VC/OK ]; then
  mkdir -p $VC; cp -r $W/val_clean18 $W/val_clean18b $VC/ && (cd $VC && md5sum -c --quiet $W/md5.txt) && touch $VC/OK || { say "valclean copy failed"; exit 1; }
fi
# dev tasks + positive control
if [ ! -e $D/tasks_dev/CTL_OK ]; then
  $PY $D/mkdev.py $D/tasks_dev > $D/mkdev.log 2>&1; grep -a '^DEV_' $D/mkdev.log | while read l; do say "$l"; done
  grep -q '^DEV_CTL_OK' $D/mkdev.log && touch $D/tasks_dev/CTL_OK || { say "dev-task control failed"; exit 1; }
fi
mk() { n=$1; shift; [ -s $D/$n.f16.pt ] && return; $PY $D/soup3.py $D/$n.f16.pt "$@" > $D/build_$n.log 2>&1 || { say "build $n failed"; return 1; }
       say "built $n: $(grep -a 'CHECK\|SOUP3_OK\|NONFLOAT' $D/build_$n.log | tr '\n' ' ' | cut -c1-300)"; }
S6=$X/soup6_21500_26000.f16.pt; A7=$X/avg_27000.f16.pt; A8=$X/avg_28000.f16.pt
mk v_ex05 $A8:3/2 $A7:-1/2; mk v_eq3 $S6:1/3 $A7:1/3 $A8:1/3; mk v_8ck $S6:3/4 $A7:1/8 $A8:1/8
until [ -e $D/res_avg_27500/DONE ]; do sleep 60; done                     # the full eval of the 27,000 + 28,000 soup first
for it in r_soup2=$D/soup_27000_28000.f16.pt r_28000=$A8 v_ex05=$D/v_ex05.f16.pt v_eq3=$D/v_eq3.f16.pt v_8ck=$D/v_8ck.f16.pt r_soup6=$S6; do
  n=${it%%=*}; f=${it#*=}
  grep -q "\"name\": \"$n\"" $D/screen.jsonl 2>/dev/null && continue
  [ -s $f ] || { say "$n: no file"; continue; }
  gpu $PY $D/screen.py --ckpt $f --name $n --out $D/screen.jsonl --dev $D/tasks_dev --vc $VC --mem-frac 0.5 > $D/screen_$n.log 2>&1
  say "$n rc=$? $(grep -a '^SCREEN_DONE' $D/screen_$n.log | cut -c13-400) $(grep -a 'Error\|Traceback' $D/screen_$n.log | tail -1 | cut -c1-160)"
done
say SCREEN_ALL_DONE
