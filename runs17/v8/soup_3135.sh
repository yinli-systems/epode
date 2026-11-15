#!/bin/bash
# Eval pod, 2026-11-15 13:15: two averages that add the last stable step 35,500 (mix v9, LR 8.78e-4) to the earlier means.
#   v_3135  = avg_31000 .. avg_35000 and avg_35500, 1/6 each (extends v_3134 by 35,000 and 35,500)
#   va9_35  = v_a 1/2 and avg_31000 .. avg_35500 1/12 each (extends va9_h, v_a 1/2 + 31k/32k 1/4)
# Each: soup3.py (fp16) -> screen (clean BPB + dev splits, screen3.jsonl) -> full suite (evalpod_avg8.sh, KF_ONCE, pseudo
# steps 27940 / 27930, same settings as every other average). GPU only under /opt/t18/gpu.lock. Log /opt/t18/soup2728/soup6.log
D=/opt/t18/soup2728; X=/opt/t18/xw23; Q=/workspace/kf_eval28/avg8q; S=/workspace/kf_eval28/soups; R=/opt/keyframe-v12-20261106
PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 TOKENIZERS_PARALLELISM=false \
       PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1 HF_ALLOW_CODE_EVAL=1
say() { echo "$(date -u +%T) SOUP3135 $*" >> $D/soup6.log; }
mkdir -p $X; cd $R || exit 1
get() {   # <src> <md5 file> <local>: copy once, md5-checked (src_ names: evalpod_avg8.sh only removes avg_<step> copies)
  local m; m=$(cat $2 | cut -c1-32)
  [ "$(md5sum < $3 2>/dev/null | cut -c1-32)" = "$m" ] || { cp $1 $3.part && mv $3.part $3; }
  [ "$(md5sum < $3 | cut -c1-32)" = "$m" ] || { say "$1 md5 MISMATCH"; exit 1; }; }
for s in 31000 32000 33000 34000 35000 35500; do get $Q/avg_$s.f16.pt $Q/avg_$s.f16.pt.md5 $X/src_$s.f16.pt; done
get $S/v_a.f16.pt $S/v_a.f16.pt.md5 $X/src_v_a.f16.pt
say "sources ok"
build() { local n=$1; shift; [ -s $D/$n.f16.pt ] || $PY $D/soup3.py $D/$n.f16.pt "$@" > $D/build_$n.log 2>&1
  say "built $n $(grep -a SOUP3_OK $D/build_$n.log | cut -c1-120)"; grep -q SOUP3_OK $D/build_$n.log; }
full() { local n=$1 p=$2 q=$D/q_$1
  ( flock 9; $PY $D/screen.py --ckpt $D/$n.f16.pt --name $n --out $D/screen3.jsonl --dev $D/tasks_dev --vc $D/valclean --mem-frac 0.5 > $D/screen3_$n.log 2>&1 ) 9> /opt/t18/gpu.lock
  say "screened $n $(grep -a "\"name\": \"$n\"" $D/screen3.jsonl | tail -1 | cut -c1-220)"
  mkdir -p $q; ln -f $D/$n.f16.pt $D/avg_$p.f16.pt; md5sum < $D/$n.f16.pt | cut -c1-32 > $q/avg_$p.f16.pt.md5
  cd /opt/t18 && KF_Q=$q KF_L=$D KF_O=$D/full_$n KF_ONCE=1 bash /opt/t18/evalpod_avg8.sh $p $p >> $D/full_$n.log 2>&1
  say "full $n rc=$? $(tail -1 $D/full_$n/summary.jsonl 2>/dev/null)"; cd $R; }
build v_3135 $X/src_31000.f16.pt:1/6 $X/src_32000.f16.pt:1/6 $X/src_33000.f16.pt:1/6 $X/src_34000.f16.pt:1/6 $X/src_35000.f16.pt:1/6 $X/src_35500.f16.pt:1/6 || exit 1
build va9_35 $X/src_v_a.f16.pt:1/2 $X/src_31000.f16.pt:1/12 $X/src_32000.f16.pt:1/12 $X/src_33000.f16.pt:1/12 $X/src_34000.f16.pt:1/12 $X/src_35000.f16.pt:1/12 $X/src_35500.f16.pt:1/12 || exit 1
full v_3135 27940
full va9_35 27930
say "SOUP3135_DONE"
