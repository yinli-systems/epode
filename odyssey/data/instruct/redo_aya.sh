#!/bin/bash
# 2026-12-02 14:58Z: Aya -> Simplified Chinese only (sample audit: English answers noisy). First-pass outputs moved to quarantine.
cd /opt/fd1t; Q=quarantine/instr_v1_20261202; s=instr_aya; L=logs/instruct_run.log
while ps -eo args | grep -E "decontam|neardup_join" | grep -v grep | grep -q $s; do sleep 10; done
mkdir -p $Q/clean $Q/decon $Q/sig; mv clean/chat/$s $Q/clean/; [ -d decon/text/chat/$s ] && mv decon/text/chat/$s $Q/decon/
ls dedup/sig | grep "^chat__${s}__" | while read f; do mv dedup/sig/$f $Q/sig/; done
/opt/fd1t/venv/bin/python /opt/pretrain_next/instruct_20261202/instruct_to_clean.py --source $s --adapter aya --lang mix --license apache-2.0 --out clean/chat/$s raw_instruct/CohereLabs__aya_dataset/data/train-*.parquet > logs/instr_$s.log 2>&1
echo "$(date -u +%T) redo_aya: done rc=$? $(head -c 200 logs/instr_$s.log)" >> $L
