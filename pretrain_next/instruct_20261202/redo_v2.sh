#!/bin/bash
# 2026-12-02 14:55Z: second pass for 4 instruction sources after the sample audit:
#   zh_r1 / zh_reason: ~1% "story outline instead of a story" R1 template; oasst2: "As a language model AI" identity phrasing;
#   opc_edu: the same "Here is the code to solve this problem:" preface on 100% of replies (now stripped).
# The first-pass outputs (clean parts + their decon text + MinHash sigs) are MOVED, not deleted, to quarantine/instr_v1_20261202/, then
# the sources are regenerated under the same names, so the post loop decontaminates and signs the new parts. Waits while any decon/sig
# process is working on one of these sources (no stale outputs).
cd /opt/fd1t; Q=quarantine/instr_v1_20261202; L=logs/instruct_run.log; say(){ echo "$(date -u +%T) redo_v2: $*" >> $L; }
S="instr_zh_r1 instr_zh_reason instr_opc_edu instr_oasst2"
pat=$(echo $S | tr ' ' '|')
while ps -eo args | grep -E "decontam|neardup_join" | grep -v grep | grep -qE "$pat"; do sleep 10; done
mkdir -p $Q/clean $Q/decon $Q/sig
for s in $S; do
  [ -d clean/chat/$s ] && mv clean/chat/$s $Q/clean/
  [ -d decon/text/chat/$s ] && mv decon/text/chat/$s $Q/decon/
  ls dedup/sig | grep "^chat__${s}__" | while read f; do mv dedup/sig/$f $Q/sig/; done
  say "moved first-pass outputs of $s to $Q"
done
R=raw_instruct; PY=/opt/fd1t/venv/bin/python; X=/opt/pretrain_next/instruct_20261202/instruct_to_clean.py
run(){ n=$1; shift; nice -n 15 $PY $X --source $n --out clean/chat/$n "$@" > logs/instr_$n.log 2>&1; say "done $n rc=$? $(head -c 300 logs/instr_$n.log)"; }
run instr_zh_r1 --adapter zh_r1 --lang mix --license apache-2.0 --max-reply 2500 --allow-code $R/Congliu__Chinese-DeepSeek-R1-Distill-data-110k/*.jsonl &
run instr_zh_reason --adapter prompt_response --lang mix --license cc-by-sa-4.0 --max-reply 2500 --allow-code --max 300000 $R/Mxode__Chinese-Reasoning-Distil-Data/*.jsonl &
run instr_opc_edu --adapter inst_resp --lang en --license mit --max-reply 3000 --allow-code $R/OpenCoder-LLM__opc-sft-stage2/educational_instruct/*.parquet &
run instr_oasst2 --adapter oasst --lang mix --license apache-2.0 $R/oasst2_threads.jsonl &
wait; say "REDO_V2_DONE"
