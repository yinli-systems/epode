#!/bin/bash
# Eval pod, 2026-11-14: uniform average of the step-27,000 and step-28,000 two-worker means, scored with the
# same queues and settings as the per-checkpoint loop (evalpod_avg8.sh: avg8 every item, MMLU 5-shot, MMLU-Pro 5-shot,
# GSM8K 8-shot CoT, HumanEval). The soup is labelled step 27500 in /opt/t18/soup2728/summary.jsonl.
# Inputs are copied from /workspace/kf_eval28/avg8q to /opt/t18/xw23 and md5-checked first (the loop removed its copies).
D=/opt/t18/soup2728; X=/opt/t18/xw23; Q=/workspace/kf_eval28/avg8q; PY=/opt/omni-tide-20261102/.venv/bin/python
mkdir -p $D/q; say() { echo "$(date -u +%T) SOUP2728 $*"; }
for s in 28000 27000; do
  f=$X/avg_$s.f16.pt; m=$(cat $Q/avg_$s.f16.pt.md5)
  [ "$(md5sum < $f 2>/dev/null | cut -c1-32)" = "$m" ] && { say "have $s"; continue; }
  cp $Q/avg_$s.f16.pt $f.part && mv $f.part $f
  [ "$(md5sum < $f | cut -c1-32)" = "$m" ] || { say "MD5 MISMATCH for $s"; exit 1; }
  say "copied $s ($m)"
done
S=$D/soup_27000_28000.f16.pt
[ -s $S ] || $PY $D/soup2.py $S $X/avg_27000.f16.pt $X/avg_28000.f16.pt || { say "soup failed"; exit 1; }
ln -sfn $S $D/q/avg_27500.f16.pt
[ -s $D/q/avg_27500.f16.pt.md5 ] || md5sum < $S | cut -c1-32 > $D/q/avg_27500.f16.pt.md5
say "soup ready $(cat $D/q/avg_27500.f16.pt.md5)"
KF_Q=$D/q KF_L=$D/q KF_O=$D KF_ONCE=1 bash /opt/t18/evalpod_avg8.sh 27500 27500
say "SOUP2728_DONE $(tail -1 $D/summary.jsonl 2>/dev/null)"
