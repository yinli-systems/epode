#!/bin/bash
# Re-probe Nemotron 3 Nano with the corrected gates (loop window 120 chars x3, "Answer: X" endings) so it is comparable with the
# Qwen3.6-35B-A3B probe; dropped samples are now saved (.drops). Starts after run_teacher_cmp9.sh (TCMP9_DONE).
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
V=/opt/vllm-q38b-venv/bin/python; PIN="taskset -c 0-85,172-257"; LOG=/opt/saga_loop/logs/teacher_cmp10.log; DI=/opt/saga_loop/distill
NM=/opt/saga_loop/dl/nemotron3_nano_30b_nvfp4
until grep -q TCMP9_DONE /opt/saga_loop/logs/teacher_cmp9.log 2>/dev/null; do sleep 15; done; sleep 30
MIX=en_textbook:300,en_qa:300,en_notes:300,en_mcq:300,en_concepts:300,en_multihop:300,en_logic:300,en_sci_mcq:300,en_reading:300,math_worked:600,multistep:300,sem_nli:300,code_sol:300,if_follow:600
echo "PROBE nemo_v3 $MIX" >> $LOG
(cd $DI && env TEACHER=$NM NOMM=1 INDEXER=0 MTP=0 KVFP8=1 MAXSEQS=1024 BATCHTOK=32768 INFLIGHT=4096 MAXTOK=3072 $PIN $V distill_gen2_en.py \
    probe_nemo_v3.jsonl $MIX 33) > $DI/probe_nemo_v3.log 2>&1 || echo "FAIL probe nemo_v3" >> $LOG
grep -a "^GEN2_DONE" $DI/probe_nemo_v3.log >> $LOG
taskset -c 86-171 /opt/vllm-venv/bin/python $DI/verify_if.py $DI/probe_nemo_v3.jsonl $DI/probe_nemo_v3.ver.jsonl >> $LOG 2>&1
python3 /opt/saga_loop/code/probe_sum.py $DI/probe_nemo_v3.ver.jsonl $MIX nemo_v3 >> $LOG 2>&1
echo TCMP10_DONE >> $LOG
