#!/bin/bash
# full conversion of the selected instruction sets -> /opt/fd1t/clean/chat/instr_*.
# Per-source caps keep the mix balanced (no single source floods the chat group). 6 conversions at a time, nice 15.
cd /opt/fd1t; R=raw_instruct; PY=/opt/fd1t/venv/bin/python; X=/opt/pretrain_next/instruct_20261202/instruct_to_clean.py; L=logs/instruct_run.log
say(){ echo "$(date -u +%T) $*" >> $L; }
N=nvidia__Nemotron-Post-Training-Dataset-v1
$PY /opt/pretrain_next/instruct_20261202/oasst_threads.py $R/OpenAssistant__oasst2/data/*.parquet $R/oasst2_threads.jsonl >> $L 2>&1
job(){ n=$1; shift; [ -f clean/chat/$n/CHAT_STATS.json ] && { say "skip $n (done)"; return; }
  say "start $n"; nice -n 15 $PY $X --source $n --out clean/chat/$n "$@" > logs/instr_$n.log 2>&1; say "done $n rc=$? $(head -c 300 logs/instr_$n.log)"; }
J=(
 "instr_nemo_math --adapter nemo_final --lang en --license cc-by-4.0 --max-reply 2500 --max 500000 $R/$N/data/math-*.parquet"
 "instr_nemo_stem --adapter nemo_final --lang en --license cc-by-4.0 --max-reply 2000 --max 400000 $R/$N/data/stem-*.parquet"
 "instr_opencode --adapter opencode --lang en --license cc-by-4.0 --max-reply 3000 --allow-code --max 500000 $R/nvidia__OpenCodeInstruct/data/train-*.parquet"
 "instr_selfoss --adapter inst_resp --lang en --license odc-by --max-reply 3000 --allow-code $R/bigcode__self-oss-instruct-sc2-exec-filter-50k/data/*.parquet"
 "instr_opc_edu --adapter inst_resp --lang en --license mit --max-reply 3000 --allow-code $R/OpenCoder-LLM__opc-sft-stage2/educational_instruct/*.parquet"
 "instr_opc_pkg --adapter inst_resp --lang en --license mit --max-reply 3000 --allow-code $R/OpenCoder-LLM__opc-sft-stage2/package_instruct/*.parquet"
 "instr_opc_mceval --adapter inst_resp --lang en --license mit --max-reply 3000 --allow-code $R/OpenCoder-LLM__opc-sft-stage2/mceval_instruct/*.parquet"
 "instr_oasst2 --adapter oasst --lang mix --license apache-2.0 $R/oasst2_threads.jsonl"
 "instr_aya --adapter aya --lang mix --license apache-2.0 $R/CohereLabs__aya_dataset/data/train-*.parquet"
 "instr_dolly --adapter dolly --lang en --license cc-by-sa-3.0 $R/databricks__databricks-dolly-15k/*.jsonl"
 "instr_zh_r1 --adapter zh_r1 --lang mix --license apache-2.0 --max-reply 2500 --allow-code $R/Congliu__Chinese-DeepSeek-R1-Distill-data-110k/*.jsonl"
 "instr_zh_smoltalk --adapter csg --lang mix --license apache-2.0 --max-reply 2500 --allow-code --max 400000 $R/OpenCSG__smoltalk-chinese/*.parquet"
 "instr_zh_reason --adapter prompt_response --lang mix --license cc-by-sa-4.0 --max-reply 2500 --allow-code --max 300000 $R/Mxode__Chinese-Reasoning-Distil-Data/*.jsonl"
)
for j in "${J[@]}"; do while [ $(jobs -r | wc -l) -ge 6 ]; do sleep 5; done; job $j & done
wait; say "INSTRUCT_ALL_DONE"
