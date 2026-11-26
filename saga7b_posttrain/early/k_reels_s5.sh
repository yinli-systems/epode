#!/bin/bash
# Reels for the 5B high-quality synthetic mix (2026-11-26. Public synthetic sources converted by
# conv_synth.py into kshards3/<domain>/part_*.jsonl (Nemotron-Pretraining-Specialized-v1.2 multiple-choice / generative / fact-seeking,
# FinePhrase faq / tutorial / table / math, chinese-cosmopedia) and, when present, our teacher's outputs (kshards3/q38_*), through the
# project's build_reels_q.py: original builder (13-gram decontamination against the test sets, exact dedup, EOT-led uint16 documents)
# plus the strict quality / repetition / length gate. Output reels_s5/<domain>/. CPU only (120 workers, leaves cores for the GPU job).
source /opt/saga_loop/code/env.sh; set -u
SH=$L/kshards3; OUT=$L/reels_s5; LG=$L/logs/k_reels_s5.log; EXTRA=""
for d in $SH/*/; do n=$(basename $d); ls $d/part_*.jsonl > /dev/null 2>&1 || continue; EXTRA="${EXTRA:+$EXTRA,}$n=$d/part_*.jsonl"; done
echo "$(date -u +%T) S5_JOBS $EXTRA" >> $LG
nice -n 10 $PY_TRAIN $L/code/build_reels_q.py --out $OUT --tokenizer /opt/keyframe-v12-20261106/tok17/bpe65536_r1.json --workers 120 --domains '' --extra "$EXTRA" >> $LG 2>&1
grep -q COMPLETE $LG && echo "$(date -u +%T) K_REELS_S5_DONE" >> $LG
