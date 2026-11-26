#!/bin/bash
# English task probe v2:
# Nemotron 3 Nano NVFP4 on all ten English tasks in non-thinking mode, then the four gold-checked tasks in thinking mode.
# Starts after run_teacher_cmp6.sh (TCMP5_DONE). Does not start production.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
V=/opt/vllm-q38b-venv/bin/python; PIN="taskset -c 0-85,172-257"; LOG=/opt/saga_loop/logs/teacher_cmp7.log; DI=/opt/saga_loop/distill
NM=/opt/saga_loop/dl/nemotron3_nano_30b_nvfp4
until grep -q TCMP5_DONE /opt/saga_loop/logs/teacher_cmp5.log 2>/dev/null; do sleep 15; done; sleep 30
pr() {  # tag mix envs...
  local t=$1 mix=$2; shift 2; echo "PROBE $t $mix $*" >> $LOG; rm -f $DI/probe_$t.jsonl.done
  (cd $DI && env TEACHER=$NM NOMM=1 INDEXER=0 MTP=0 KVFP8=1 MAXSEQS=1024 BATCHTOK=32768 INFLIGHT=4096 "$@" $PIN $V distill_gen2_en.py \
      probe_$t.jsonl $mix 33) > $DI/probe_$t.log 2>&1 || echo "FAIL probe $t" >> $LOG
  grep -a "^GEN2_DONE" $DI/probe_$t.log >> $LOG
  taskset -c 86-171 /opt/vllm-venv/bin/python $DI/verify_if.py $DI/probe_$t.jsonl $DI/probe_$t.ver.jsonl >> $LOG 2>&1
  python3 /opt/saga_loop/code/probe_sum.py $DI/probe_$t.ver.jsonl $mix $t >> $LOG 2>&1; sleep 20
}
pr en_nothink en_textbook:300,en_qa:300,en_notes:300,en_mcq:300,en_concepts:300,en_multihop:300,en_logic:300,en_sci_mcq:300,en_reading:300,math_worked:600,multistep:300,sem_nli:300,code_sol:300,if_follow:600 MAXTOK=3072
pr en_think math_worked:600,en_sci_mcq:300,en_logic:300,en_multihop:300,sem_nli:300,code_sol:300 THINK=1 MAXTOK=6144
echo TCMP7_DONE >> $LOG
