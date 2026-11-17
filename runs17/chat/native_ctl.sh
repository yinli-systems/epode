#!/bin/bash
# Positive control: score the two base models with their original native harness (protocol v13, same items and flags
# as eval_mid15.sh / eval_e06.py). Expected: Verse 1B avg8 63.18 (mid15 step 2000), Canto 3.3B avg8 67.89 (soup 1000+2000).
cd /opt/keyframe-v12-20261106; PY=/opt/chat17/venv/bin/python; O=/opt/chat17/eval/native; mkdir -p $O
export PYTHONPATH=$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1
W=/opt/chat17/weights
$PY eval_kf12.py --ckpt $W/verse1b_mid15_2000.pt --cfg kf14_A_cfg.json --tokenizer tok/bpe49152.json --out $O/verse1b.json \
  --tasks mc,bpb,humaneval,humaneval_raw,humaneval_rstrip,mbpp,gsm8k --mc 100000 --docs 300 --gsm 400 --mbpp 200 --he-strip 2>&1 | grep -vE "^\s*$" | tail -5
$PY eval_e06.py --ckpt $W/canto3b_soup_1000_2000.pt --out $O/canto3b.json 2>&1 | tail -5
echo NATIVE_CTL_DONE
