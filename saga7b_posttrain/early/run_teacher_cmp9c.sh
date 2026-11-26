#!/bin/bash
# Fast queue (2026-11-26: only what the production decision still needs - math diagnosis (Nemotron, cleaned math
# source, Math-Verify, drops saved), Qwen3.6-35B-A3B quality set and 14-task English probe. Starts as soon as the GPU is free.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
V=/opt/vllm-q38b-venv/bin/python; VV=/opt/vllm-venv/bin/python; PIN="taskset -c 0-85,172-257"; CPU="taskset -c 86-171"
LOG=/opt/saga_loop/logs/teacher_cmp9.log; DI=/opt/saga_loop/distill; cd /opt/saga_loop/code
NM=/opt/saga_loop/dl/nemotron3_nano_30b_nvfp4; Q6=/opt/saga_loop/dl/qwen36_35b_a3b_nvfp4
while ps -eo args | grep -q "[t]eacher_quality.py\|[V]LLM::EngineCore"; do sleep 5; done; sleep 15
probe() {  # tag teacher mix envs...
  local t=$1 d=$2 mix=$3; shift 3; echo "PROBE $t $mix $*" >> $LOG
  (cd $DI && env TEACHER=$d INDEXER=0 MTP=0 KVFP8=1 MAXSEQS=1024 BATCHTOK=32768 INFLIGHT=4096 MAXTOK=3072 DROPS=1 "$@" $PIN $V \
      distill_gen2_en.py probe_$t.jsonl $mix 33) > $DI/probe_$t.log 2>&1 || echo "FAIL probe $t" >> $LOG
  grep -a "^GEN2_DONE" $DI/probe_$t.log >> $LOG
  $CPU $VV $DI/verify_if.py $DI/probe_$t.jsonl $DI/probe_$t.v1.jsonl >> $LOG 2>&1
  $CPU $VV $DI/verify_math.py $DI/probe_$t.v1.jsonl $DI/probe_$t.ver.jsonl >> $LOG 2>&1
  python3 /opt/saga_loop/code/probe_sum.py $DI/probe_$t.ver.jsonl $mix $t >> $LOG 2>&1; sleep 10
}
probe math_nemo $NM math_worked:600 NOMM=1 MAXTOK=4096
MM=$(python3 -c "import json; c=json.load(open('$Q6/config.json')); print('0' if 'vision_config' in c else '1')"); echo "CONFIG NOMM=$MM" >> $LOG
echo "RUN quality q36" >> $LOG; NOMM=$MM KVFP8=1 $PIN $V teacher_quality.py $Q6 q36_nvfp4 >> $LOG 2>&1 || echo "FAIL quality q36" >> $LOG; sleep 10
probe q36_nothink $Q6 en_textbook:300,en_qa:300,en_notes:300,en_mcq:300,en_concepts:300,en_multihop:300,en_logic:300,en_sci_mcq:300,en_reading:300,math_worked:600,multistep:300,sem_nli:300,code_sol:300,if_follow:600 NOMM=$MM
echo TCMP9_DONE >> $LOG
