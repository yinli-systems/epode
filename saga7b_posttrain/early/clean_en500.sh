#!/bin/bash
# Cleaning of the English 500M distillation mix (2026-11-26. CPU only, NUMA node 1
# (the generator runs on node 0). For each finished phase (its *.ver.jsonl written by gen_en500b.sh's post step):
#   conv_en500.py (exact dedup, one domain per task, short items grouped) -> build_reels_q.py (the project's builder: 13-gram
#   decontamination, exact dedup, quality / repetition / length gate; EOT-led uint16 reels) into reels_en500/
# then decon_clean_s5.py (second stage, 59 test sets, decon_all23) into the shared clean root reels_en500c/<domain>/ (report per phase).
# Each phase builds into its own root reels_en500_<phase>/ so the builder never touches another phase's output.
source /opt/saga_loop/code/env.sh; set -u
O=/opt/saga_loop/distill/out; SH=$L/kshards4; R2=$L/reels_en500c; LG=$L/logs/clean_en500.log
CPU="taskset -c 86-171,258-343"; TOK=/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json
for ph in N1 K N2; do
  until [ -s $O/en500_$ph.ver.jsonl ] && ! pgrep -f "verify_math.py $O/en500_$ph" > /dev/null; do sleep 60; done
  echo "$(date -u +%T) PHASE $ph verified: $(wc -l < $O/en500_$ph.ver.jsonl) records" >> $LG
  $CPU python3 $L/code/conv_en500.py $O/en500_$ph.ver.jsonl >> $LG 2>&1
  R1=$L/reels_en500_$ph; EXTRA=""                     # own output root per phase: the builder never sees another phase's reels
  for d in $SH/en500_*/; do n=$(basename $d); grep -qx "$n" $SH/_built.txt 2>/dev/null && continue; EXTRA="${EXTRA:+$EXTRA,}$n=$d/part_*.jsonl"; done
  if [ -n "$EXTRA" ]; then
    nice -n 10 $CPU $PY_TRAIN $L/code/build_reels_q.py --out $R1 --tokenizer $TOK --workers 80 --domains '' --extra "$EXTRA" >> $LG 2>&1
    echo "$EXTRA" | tr ',' '\n' | cut -d= -f1 >> $SH/_built.txt
    nice -n 10 $CPU $PY_TRAIN $L/code/decon_clean_s5.py $R1 $R2 64 >> $LG 2>&1 && mv $R2/_decon_s5.json $R2/_decon_$ph.json
  fi
  echo "$(date -u +%T) REELS+DECON $ph done" >> $LG
done
echo "$(date -u +%T) CLEAN_EN500_DONE" >> $LG
