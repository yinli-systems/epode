#!/bin/bash
# Eval pod, 2026-11-15 17:0x:
#   vx35 = va9_35 1/2 + v_3536 1/2 (soup3.py, fp16; both local in /opt/t18/soup2728). Same priority handling as soup_3536.sh:
#   bench26w main loop paused (SIGSTOP, nothing killed), the queued vllm_mc control waiter removed and re-queued after.
#   Full suite (evalpod_avg8.sh KF_ONCE, pseudo step 27910), then the screen. Log /opt/t18/soup2728/soup8.log
D=/opt/t18/soup2728; R=/opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 TOKENIZERS_PARALLELISM=false \
       PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1 HF_ALLOW_CODE_EVAL=1
say() { echo "$(date -u +%T) SOUPVX $*" >> $D/soup8.log; }
cd $R || exit 1
for f in va9_35 v_3536; do [ -s $D/$f.f16.pt ] || { say "$f missing"; exit 1; }; done
[ -s $D/vx35.f16.pt ] || $PY $D/soup3.py $D/vx35.f16.pt $D/va9_35.f16.pt:1/2 $D/v_3536.f16.pt:1/2 > $D/build_vx35.log 2>&1
say "built vx35 $(grep -a SOUP3_OK $D/build_vx35.log | cut -c1-120)"; grep -q SOUP3_OK $D/build_vx35.log || exit 1
for p in $(pgrep -f "SOUP3536_DONE"); do kill $p; done; say "vllm_mc control waiter removed (re-queued at the end)"
until grep -q "SOUP3536_DONE" $D/soup7.log; do sleep 10; done          # v_3536 screen still holds the GPU
B=$(pgrep -of "bench26w.sh /opt"); [ -n "$B" ] && kill -STOP $B && say "paused bench26w main loop pid $B"
trap '[ -n "$B" ] && kill -CONT $B && say "resumed bench26w pid $B"; cd /opt/t18/bench26 && nohup bash /opt/t18/bench26/vmc_control2.sh > /opt/t18/bench26/vmc_control2.out 2>&1 < /dev/null & say "vllm_mc control re-queued"' EXIT
q=$D/q_vx35; mkdir -p $q; ln -f $D/vx35.f16.pt $D/avg_27910.f16.pt; md5sum < $D/vx35.f16.pt | cut -c1-32 > $q/avg_27910.f16.pt.md5
cd /opt/t18 && KF_Q=$q KF_L=$D KF_O=$D/full_vx35 KF_ONCE=1 bash /opt/t18/evalpod_avg8.sh 27910 27910 >> $D/full_vx35.log 2>&1
say "full vx35 rc=$? $(tail -1 $D/full_vx35/summary.jsonl 2>/dev/null)"
cd $R; ( flock 9; $PY $D/screen.py --ckpt $D/vx35.f16.pt --name vx35 --out $D/screen3.jsonl --dev $D/tasks_dev --vc $D/valclean --mem-frac 0.5 > $D/screen3_vx35.log 2>&1 ) 9> /opt/t18/gpu.lock
say "screened vx35 $(grep -a '"name": "vx35"' $D/screen3.jsonl | tail -1 | cut -c1-200)"
say SOUPVX_DONE
