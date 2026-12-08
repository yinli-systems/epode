#!/bin/bash
# Evaluate mid-training checkpoints with the v13 protocol (HumanEval with stripped prompts, as for public models).
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; mkdir -p runs14/1b_eval
export PYTHONPATH=$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace:/opt/keyframe-mm-quality-v11-20261106 PYTHONUNBUFFERED=1
for s in 4000 8000 12000 16000 19200 22000 24000; do P=$(printf '%07d' $s)
  until [ -s runs14/1b/step_$P.pt ]; do sleep 30; done; sleep 40; cp runs14/1b/step_$P.pt /tmp/ev14_1b.pt
  timeout 1500 $PY eval_kf12.py --ckpt /tmp/ev14_1b.pt --cfg kf14_A_cfg.json --tokenizer tok/bpe49152.json --out runs14/1b_eval/step_$s.json --tasks mc,bpb,humaneval,humaneval_raw,humaneval_rstrip,mbpp,gsm8k --mc 100000 --docs 300 --gsm 400 --mbpp 200 --he-strip 2>&1 | grep -E '^EVAL|Error' | cut -c1-1500
  echo EVALED $s $(date -u +%H:%M)
done
