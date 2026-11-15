#!/bin/bash
# Eval pod, 2026-11-15 16:3x:
#   v_3536 = avg_35000, avg_35500, avg_36000, avg_36500, 1/4 each (soup3.py, fp16); two stable steps and the first two
#   decay steps. Priority: the baseline runner bench26w.sh is paused with SIGSTOP on its main loop only (its current
#   model hold finishes and releases the lock; nothing is killed) and resumed with SIGCONT afterwards.
#   Full suite (evalpod_avg8.sh KF_ONCE, pseudo step 27920), then the screen (clean BPB + dev). Log /opt/t18/soup2728/soup7.log
D=/opt/t18/soup2728; X=/opt/t18/xw23; Q=/workspace/kf_eval28/avg8q; R=/opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 TOKENIZERS_PARALLELISM=false \
       PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1 HF_ALLOW_CODE_EVAL=1
say() { echo "$(date -u +%T) SOUP3536 $*" >> $D/soup7.log; }
cd $R || exit 1
for s in 35000 35500 36000 36500; do f=$X/src_$s.f16.pt; m=$(cut -c1-32 $Q/avg_$s.f16.pt.md5)
  [ "$(md5sum < $f 2>/dev/null | cut -c1-32)" = "$m" ] || { cp $Q/avg_$s.f16.pt $f.part && mv $f.part $f; }
  [ "$(md5sum < $f | cut -c1-32)" = "$m" ] || { say "$s md5 MISMATCH"; exit 1; }; done
say "sources ok"
[ -s $D/v_3536.f16.pt ] || $PY $D/soup3.py $D/v_3536.f16.pt $X/src_35000.f16.pt:1/4 $X/src_35500.f16.pt:1/4 $X/src_36000.f16.pt:1/4 $X/src_36500.f16.pt:1/4 > $D/build_v_3536.log 2>&1
say "built v_3536 $(grep -a SOUP3_OK $D/build_v_3536.log | cut -c1-120)"; grep -q SOUP3_OK $D/build_v_3536.log || exit 1
B=$(pgrep -of "bench26w.sh /opt"); [ -n "$B" ] && kill -STOP $B && say "paused bench26w main loop pid $B"
trap '[ -n "$B" ] && kill -CONT $B && say "resumed bench26w pid $B"' EXIT
q=$D/q_v_3536; mkdir -p $q; ln -f $D/v_3536.f16.pt $D/avg_27920.f16.pt; md5sum < $D/v_3536.f16.pt | cut -c1-32 > $q/avg_27920.f16.pt.md5
cd /opt/t18 && KF_Q=$q KF_L=$D KF_O=$D/full_v_3536 KF_ONCE=1 bash /opt/t18/evalpod_avg8.sh 27920 27920 >> $D/full_v_3536.log 2>&1
say "full v_3536 rc=$? $(tail -1 $D/full_v_3536/summary.jsonl 2>/dev/null)"
cd $R; ( flock 9; $PY $D/screen.py --ckpt $D/v_3536.f16.pt --name v_3536 --out $D/screen3.jsonl --dev $D/tasks_dev --vc $D/valclean --mem-frac 0.5 > $D/screen3_v_3536.log 2>&1 ) 9> /opt/t18/gpu.lock
say "screened v_3536 $(grep -a '"name": "v_3536"' $D/screen3.jsonl | tail -1 | cut -c1-200)"
say SOUP3536_DONE
