#!/bin/bash
# New eval pod, 2026-11-15: v_3134 = mean of the four mix-v9 two-worker means 31,000 / 32,000 / 33,000 / 34,000 (1/4 each,
# soup3.py, fp16), then the screen (clean BPB + dev splits, beside v_a / va9_h / va9_t in screen3.jsonl) and the full
# suite (evalpod_avg8.sh, pseudo step 27970, same settings as every other average). Log /opt/t18/soup2728/soup5.log
D=/opt/t18/soup2728; X=/opt/t18/xw23; Q=/workspace/kf_eval28/avg8q; R=/opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 TOKENIZERS_PARALLELISM=false \
       PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1 HF_ALLOW_CODE_EVAL=1
say() { echo "$(date -u +%T) SOUP3134 $*" >> $D/soup5.log; }
mkdir -p $X; cd $R || exit 1
for s in 31000 32000 33000 34000; do f=$X/src_$s.f16.pt; m=$(cat $Q/avg_$s.f16.pt.md5)
  [ "$(md5sum < $f 2>/dev/null | cut -c1-32)" = "$m" ] || { cp $Q/avg_$s.f16.pt $f.part && mv $f.part $f; }
  [ "$(md5sum < $f | cut -c1-32)" = "$m" ] || { say "$s md5 MISMATCH"; exit 1; }; done   # src_ names: evalpod_avg8.sh only removes avg_<step> copies
[ -s $D/v_3134.f16.pt ] || $PY $D/soup3.py $D/v_3134.f16.pt $X/src_31000.f16.pt:1/4 $X/src_32000.f16.pt:1/4 $X/src_33000.f16.pt:1/4 $X/src_34000.f16.pt:1/4 > $D/build_v_3134.log 2>&1
say "built v_3134 $(grep -a SOUP3_OK $D/build_v_3134.log | cut -c1-120)"; grep -q SOUP3_OK $D/build_v_3134.log || exit 1
( flock 9; $PY $D/screen.py --ckpt $D/v_3134.f16.pt --name v_3134 --out $D/screen3.jsonl --dev $D/tasks_dev --vc $D/valclean --mem-frac 0.5 > $D/screen3_v_3134.log 2>&1 ) 9> /opt/t18/gpu.lock
say "screened v_3134 $(grep -a '"name": "v_3134"' $D/screen3.jsonl | cut -c1-200)"
q=$D/q_v_3134; mkdir -p $q; ln -f $D/v_3134.f16.pt $D/avg_27970.f16.pt; md5sum < $D/v_3134.f16.pt | cut -c1-32 > $q/avg_27970.f16.pt.md5
cd /opt/t18 && KF_Q=$q KF_L=$D KF_O=$D/full_v_3134 KF_ONCE=1 bash /opt/t18/evalpod_avg8.sh 27970 27970 >> $D/full_v_3134.log 2>&1
say "full v_3134 rc=$? $(tail -1 $D/full_v_3134/summary.jsonl 2>/dev/null)"
