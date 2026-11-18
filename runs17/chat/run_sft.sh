#!/bin/bash
# SFT of one model on a packed mix, then the full suite of the last checkpoint (and of the 2-checkpoint soup).
# usage: run_sft.sh NAME KIND MIX EPOCHS LR [micro accum]
N=$1; K=$2; MX=$3; EP=$4; LR=$5; MI=${6:-16}; AC=${7:-4}
C=/opt/chat17; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; PY=$C/venv/bin/python
export PYTHONPATH=$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=$C/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
D=$C/data/mix/$MX/pack_$K; O=$C/runs/$N
W=$([ $K = verse1b ] && echo $C/weights/verse1b_mid15_2000.pt || echo $C/weights/canto3b_soup_1000_2000.pt)
ROWS=$($PY -c "import json;print(json.load(open('$D/meta.json'))['rows'])")
STEPS=$($PY -c "print(max(50, round($ROWS * $EP / ($MI * $AC))))")
echo "SFT $N kind $K mix $MX rows $ROWS epochs $EP -> $STEPS steps, lr $LR, batch $((MI * AC)) rows"
$PY $RC/train_chat.py --kind $K --init $W --data $D --out $O --steps $STEPS --micro $MI --accum $AC --lr $LR --warmup 30 \
  --save-every $(( (STEPS + 3) / 4 )) --val-every 100 2>&1 | grep -E 'val_loss|saved|"step": [0-9]*00,|Traceback|Error' | cut -c1-300
last=$(ls $O/step_*.pt | tail -1); X=$C/hfx/$N; [ -d $X ] || $PY $RC/export_small.py $K $last $X
L=$C/persist.list; for e in "file $last" "file $O/log.jsonl"; do grep -qxF "$e" $L || echo "$e" >> $L; done   # final checkpoint + log to /workspace
flock $C/suite.lock bash $RC/suite_small.sh $N $K $last $X     # one suite at a time (each fills the GPU)
echo RUN_SFT_DONE $N
