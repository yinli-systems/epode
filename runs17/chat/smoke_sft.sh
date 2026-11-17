#!/bin/bash
# Trainer smoke test (both models, 220 optimizer steps each, Tulu-3 subset): stability, loss / val-loss trend, throughput,
# memory; then export + vLLM chat generation of the step-220 checkpoint through chat_eval.py (template end to end).
C=/opt/chat17; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; PY=$C/venv/bin/python; D=$C/data/smoke; mkdir -p $D $C/runs
export PYTHONPATH=$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=$C/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
[ -s $D/tulu30k.jsonl ] || $PY $RC/smoke_data.py $D/tulu30k.jsonl
[ -s $D/tulu30k.clean.jsonl ] || $PY $RC/decon_chat.py check $D/tulu30k.jsonl $D/tulu30k.clean.jsonl
for K in verse1b canto3b; do
  [ -s $D/pack_$K/meta.json ] || $PY $RC/pack_sft.py --kind $K --spec $D/tulu30k.clean.jsonl=1 --out $D/pack_$K | grep -E "PACKED|SRC"
done
W=$C/weights
$PY $RC/train_chat.py --kind verse1b --init $W/verse1b_mid15_2000.pt --data $D/pack_verse1b --out $C/runs/smoke_v --steps 220 --micro 16 --accum 4 \
   --lr 1e-4 --warmup 20 --save-every 220 --val-every 50 2>&1 | grep -E '"step": (1|10|50|100|150|200|220),|val_loss|saved|Error|Traceback|error' | cut -c1-400
$PY $RC/train_chat.py --kind canto3b --init $W/canto3b_soup_1000_2000.pt --data $D/pack_canto3b --out $C/runs/smoke_c --steps 220 --micro 8 --accum 8 \
   --lr 1e-4 --warmup 20 --save-every 220 --val-every 50 2>&1 | grep -E '"step": (1|10|50|100|150|200|220),|val_loss|saved|Error|Traceback|error' | cut -c1-400
echo SMOKE_SFT_DONE
