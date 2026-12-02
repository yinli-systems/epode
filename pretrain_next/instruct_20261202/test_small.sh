#!/bin/bash
# small end-to-end test of every adapter on one file each (3,000 kept rows max) -> /opt/tmp/instr_test/<name>, then print stats + samples
cd /opt/fd1t; R=raw_instruct; O=/opt/tmp/instr_test; rm -rf $O; mkdir -p $O; PY=/opt/fd1t/venv/bin/python; X=/opt/pretrain_next/instruct_20261202/instruct_to_clean.py
f1(){ ls $R/$1/$2 2>/dev/null | head -1; }
run(){ n=$1; shift; nice -n 10 $PY $X --source $n --out $O/$n --max 3000 "$@" > $O/$n.stats 2>&1; echo "== $n: $(head -c 700 $O/$n.stats)"; }
run nemo_chat   --adapter nemo_final --lang mix --license cc-by-4.0 $(f1 nvidia__Nemotron-Post-Training-Dataset-v1 'data/chat-*.parquet')
run nemo_math   --adapter nemo_final --lang en --license cc-by-4.0 --max-reply 2500 $(f1 nvidia__Nemotron-Post-Training-Dataset-v1 'data/math-*.parquet')
run nemo_code   --adapter nemo_final --lang en --license cc-by-4.0 --max-reply 3000 --allow-code $(f1 nvidia__Nemotron-Post-Training-Dataset-v1 'data/code-*.parquet')
run nemo_stem   --adapter nemo_final --lang en --license cc-by-4.0 --max-reply 2000 $(f1 nvidia__Nemotron-Post-Training-Dataset-v1 'data/stem-*.parquet')
run opencode    --adapter opencode --lang en --license cc-by-4.0 --max-reply 3000 --allow-code $(f1 nvidia__OpenCodeInstruct 'data/train-*.parquet')
run selfoss     --adapter inst_resp --lang en --license odc-by --max-reply 3000 --allow-code $(f1 bigcode__self-oss-instruct-sc2-exec-filter-50k 'data/*.parquet')
run opc_edu     --adapter inst_resp --lang en --license mit --max-reply 3000 --allow-code $(f1 OpenCoder-LLM__opc-sft-stage2 'educational_instruct/*.parquet')
