#!/bin/bash
# Eval pod, 2026-11-15: the code columns of bench26 for our best average va9_t (HumanEval+ 0-shot, MBPP and MBPP+ 3-shot),
# with fulleval7b.py as for every checkpoint; avg8, GSM8K CoT and HumanEval come from its full eval (full_va9_t).
# GPU under /opt/t18/gpu.lock, yielding to published decay checkpoints. Output /opt/t18/bench26/ours_va9_t/
O=/opt/t18/bench26; R=/opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; S=/workspace/kf_eval28/soups
X=/opt/t18/xw23/src_va9_t.f16.pt; cd $R || exit 1
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 TOKENIZERS_PARALLELISM=false \
       PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EPODE_MOE_GROUPED=1 HF_ALLOW_CODE_EVAL=1
say() { echo "$(date -u +%T) OURS26 $*" >> $O/run.log; }
m=$(cut -c1-32 $S/va9_t.f16.pt.md5)
[ "$(md5sum < $X 2>/dev/null | cut -c1-32)" = "$m" ] || { cp $S/va9_t.f16.pt $X.part && mv $X.part $X; }
[ "$(md5sum < $X | cut -c1-32)" = "$m" ] || { say "va9_t md5 MISMATCH"; exit 1; }
pending() { local s; for s in 36000 37000 38000 39000; do
  [ -e /workspace/kf_eval28/avg8q/avg_$s.f16.pt.md5 ] && ! grep -q "\"step\": $s," /opt/t18/avg8q/summary.jsonl 2>/dev/null && return 0; done; return 1; }
while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; EPODE_FAST_GEN=1 $PY runs17/fulleval7b.py --ckpt $X --out $O/ours_va9_t --mem-frac 0.5 \
      --specs humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 > $O/ours_va9_t.log 2>&1 < /dev/null ) 9> /opt/t18/gpu.lock
  rc=$?; [ $rc = 75 ] || break; sleep 5; done
say "va9_t code rc=$rc $(grep -a FULLEVAL_DONE $O/ours_va9_t.log | cut -c1-260 | tr '\n' ' ')"
