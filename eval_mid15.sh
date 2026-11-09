#!/bin/bash
# Evaluate the v15 mid-training checkpoints (worker 0's pod) with the same command as the 1B evals, then back up the
# final one to /workspace with a SHA-256 read-back. Step 24000 of the 1B is the reference (runs14/1b_eval/step_24000.json).
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; mkdir -p runs14/mid15_eval
export PYTHONPATH=$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace:/opt/keyframe-mm-quality-v11-20261106 PYTHONUNBUFFERED=1
for s in 500 1000 1500 2000; do P=$(printf '%07d' $s)
  until [ -s runs14/mid15/step_$P.pt ]; do sleep 30; done; sleep 40; cp runs14/mid15/step_$P.pt /tmp/ev15_mid.pt
  timeout 1500 $PY eval_kf12.py --ckpt /tmp/ev15_mid.pt --cfg kf14_A_cfg.json --tokenizer tok/bpe49152.json --out runs14/mid15_eval/step_$s.json --tasks mc,bpb,humaneval,humaneval_raw,humaneval_rstrip,mbpp,gsm8k --mc 100000 --docs 300 --gsm 400 --mbpp 200 --he-strip 2>&1 | grep -E '^EVAL|Error' | cut -c1-1500
  echo EVALED $s $(date -u +%H:%M)
done
B=/workspace/keyframe_v12_20261106/ckpt15_mid; mkdir -p $B; f=runs14/mid15/step_0002000.pt
a=$(sha256sum $f | cut -d' ' -f1); cp $f $B/step_0002000.pt.part && mv $B/step_0002000.pt.part $B/step_0002000.pt
b=$(sha256sum $B/step_0002000.pt | cut -d' ' -f1)
[ "$a" = "$b" ] && { echo $a > $B/step_0002000.pt.verified; echo "VERIFIED mid15 step_0002000.pt $(date -u +%H:%M)"; } || echo "MISMATCH mid15 step_0002000.pt"
