#!/bin/bash
# Qwen3.6-35B-A3B NVFP4 (nvidia, Apache-2.0) as teacher (2026-11-26: throughput, 600-item quality set
# (non-thinking), and the same 14-task English probe as Nemotron. Starts after run_teacher_cmp8.sh (TCMP8_DONE) and the download.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
V=/opt/vllm-q38b-venv/bin/python; PIN="taskset -c 0-85,172-257"; LOG=/opt/saga_loop/logs/teacher_cmp9.log; DI=/opt/saga_loop/distill
Q6=/opt/saga_loop/dl/qwen36_35b_a3b_nvfp4; cd /opt/saga_loop/code
until grep -q TCMP8_DONE /opt/saga_loop/logs/teacher_cmp8.log 2>/dev/null; do sleep 15; done
until grep -qE "DL_DONE|DL_FAIL" /opt/saga_loop/logs/dl_q36_35b.log 2>/dev/null; do sleep 15; done; sleep 30
MM=$(python3 -c "import json; c=json.load(open('$Q6/config.json')); print('0' if 'vision_config' in c else '1')")      # NOMM for text-only
HASMTP=$(python3 -c "import json; c=json.load(open('$Q6/config.json')); t=c.get('text_config', c); print(1 if (t.get('mtp_num_hidden_layers') or t.get('num_nextn_predict_layers')) else 0)")
echo "CONFIG NOMM=$MM HASMTP=$HASMTP" >> $LOG
b() { echo "RUN $*" >> $LOG; env "$@" $PIN $V teacher_bench.py >> $LOG 2>&1 || echo "FAIL $*" >> $LOG; sleep 20; }
b D=$Q6 TAG=q36_m0 MTP=0 KVFP8=1 NOMM=$MM
[ "$HASMTP" = 1 ] && b D=$Q6 TAG=q36_m1 MTP=1 KVFP8=1 NOMM=$MM
echo "RUN quality q36" >> $LOG; NOMM=$MM KVFP8=1 $PIN $V teacher_quality.py $Q6 q36_nvfp4 >> $LOG 2>&1 || echo "FAIL quality q36" >> $LOG; sleep 20
MIX=en_textbook:300,en_qa:300,en_notes:300,en_mcq:300,en_concepts:300,en_multihop:300,en_logic:300,en_sci_mcq:300,en_reading:300,math_worked:600,multistep:300,sem_nli:300,code_sol:300,if_follow:600
echo "PROBE q36_nothink $MIX" >> $LOG
(cd $DI && env TEACHER=$Q6 NOMM=$MM INDEXER=0 MTP=0 KVFP8=1 MAXSEQS=1024 BATCHTOK=32768 INFLIGHT=4096 MAXTOK=3072 $PIN $V distill_gen2_en.py \
    probe_q36_nothink.jsonl $MIX 33) > $DI/probe_q36_nothink.log 2>&1 || echo "FAIL probe q36" >> $LOG
grep -a "^GEN2_DONE" $DI/probe_q36_nothink.log >> $LOG
taskset -c 86-171 /opt/vllm-venv/bin/python $DI/verify_if.py $DI/probe_q36_nothink.jsonl $DI/probe_q36_nothink.ver.jsonl >> $LOG 2>&1
python3 /opt/saga_loop/code/probe_sum.py $DI/probe_q36_nothink.ver.jsonl $MIX q36_nothink >> $LOG 2>&1
echo TCMP9_DONE >> $LOG
