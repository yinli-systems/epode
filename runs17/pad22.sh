#!/bin/bash
# Ten-option training questions in the MMLU-Pro layout and option-count distribution (mcq_pad22.py), two shuffles per
# set, from this pod's half of the cleaned human-written sets; plus one pass over a slice of the two large
# MMLU-style sets for breadth of topics. Run on a PAUSED trainer pod. Output /opt/data22/pad/<set>_p<k>/ ; not in any mix.
R=/opt/keyframe-v12-20261106; S=/opt/data17/reels65; O=/opt/data22/pad; PY=/opt/omni-tide-20261102/.venv/bin/python; mkdir -p $O
ps -eo args | grep "train_text13.py" | grep -v grep | grep -q . && { echo "REFUSED: the trainer is running"; exit 1; }
job() { src=$1; name=$2; seed=$3; max=${4:-0}; [ -d $S/$src ] || { echo "no $S/$src"; return; }
        $PY /opt/data22/code/mcq_pad22.py --src $(readlink -f $S/$src) --out $O/$name --tok $R/tok17/bpe65536_r1.json --seed $seed --max-tokens $max 2>&1 | tail -1 | cut -c1-900; }
for set in b18_mcq4 b17_medmcqa b17_medqa b17_logic_mc b17_aqua b17_mmlu_aux b17_race b18_mcq10; do job ${set}_c ${set}_p1 22 & job ${set}_c ${set}_p2 1022 & done
job sci_mmlu_bal sci_mmlu_p1 22 40000000 & job fc_mmlu_bal fc_mmlu_p1 22 60000000 &
wait; echo "PAD22_DONE $(du -sh $O | cut -f1)"
