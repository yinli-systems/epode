#!/bin/bash
# More shuffles of the lettered benchmark-format sets (2026-11-13). The cleaned sets <set>_c hold every question once,
# with one option order. For 3 passes the same order would come back 3 times; here every further pass gets its own
# order: <set>_c2, _c3 (and _c4 for the ten-option sets), same questions, options re-shuffled by mcq_fix20.py with another
# seed, the key uniform over the letters each time. Run on a PAUSED trainer pod (it uses many cores): each pod builds from
# its own half. Output: /opt/data22/fmt/<set>_c<k>/ ; nothing is linked into the mix here.
R=/opt/keyframe-v12-20261106; S=/opt/data17/reels65; O=/opt/data22/fmt; PY=/opt/omni-tide-20261102/.venv/bin/python; mkdir -p $O
ps -eo args | grep "train_text13.py" | grep -v grep | grep -q . && { echo "REFUSED: the trainer is running"; exit 1; }
job() { set=$1; k=$2; [ -d $S/${set}_c ] || { echo "no $S/${set}_c"; return; }
        $PY /opt/data22/code/mcq_fix20.py --src $(readlink -f $S/${set}_c) --out $O/${set}_c$k --tok $R/tok17/bpe65536_r1.json --seed $((2020 + 1000 * k)) 2>&1 | tail -1 | cut -c1-600; }
for set in b17_mmlupro_style b18_mcq10; do for k in 2 3 4; do job $set $k & done; done
for set in b18_mcq4 b17_mmlu_aux b17_csqa b17_medmcqa b17_medqa b17_aqua b17_logic_mc b17_race; do for k in 2 3; do job $set $k & done; done
wait; echo "FMT22_DONE $(du -sh $O | cut -f1)"
