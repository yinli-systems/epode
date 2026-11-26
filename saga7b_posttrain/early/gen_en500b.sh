#!/bin/bash
# English 500M mix, driver v2 (2026-11-26): phase K failed in v1 (Qwen3.6 is multimodal -> vLLM spawns the engine -> the
# unguarded generator re-ran in the child). Order now: N1 (already running as pid $1) -> K with the __main__-guarded
# generator distill_gen2_en_g.py -> N2. Same mixes, seeds and outputs as gen_en500.sh (resumable via OUT.done).
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
V=/opt/vllm-q38b-venv/bin/python; VV=/opt/vllm-venv/bin/python; PIN="taskset -c 0-85,172-257"; CPU="taskset -c 86-171,258-343"
DI=/opt/saga_loop/distill; O=$DI/out; LOG=/opt/saga_loop/logs/gen_en500.log; cd $DI
NM=/opt/saga_loop/dl/nemotron3_nano_30b_nvfp4; KT=/opt/saga_loop/dl/qwen36_35b_a3b_nvfp4
post() {
  ( $CPU $VV $DI/verify_if.py $1 ${1%.jsonl}.v1.jsonl && $CPU $VV $DI/verify_math.py ${1%.jsonl}.v1.jsonl ${1%.jsonl}.ver.jsonl \
    && python3 /opt/saga_loop/code/probe_sum.py ${1%.jsonl}.ver.jsonl $2 $(basename $1) ) >> $LOG 2>&1 &
}
run() {
  local t=$1 d=$2 mix=$3; shift 3; echo "PHASE $t $(date -u +%T) teacher=$d mix=$mix $*" >> $LOG
  env TEACHER=$d INDEXER=0 MTP=0 KVFP8=1 MAXSEQS=1024 BATCHTOK=32768 INFLIGHT=4096 DROPS=1 "$@" $PIN $V distill_gen2_en_g.py \
      $O/en500_$t.jsonl $mix 41 > $O/en500_$t.log 2>&1 || echo "FAIL phase $t" >> $LOG
  grep -a "^GEN2_DONE" $O/en500_$t.log >> $LOG; post $O/en500_$t.jsonl $mix; sleep 20
}
MK=en_textbook:32000,en_qa:45000,en_notes:22000,en_mcq:45000,en_concepts:18000,en_reading:45000,en_howto:25000,en_daily_qa:25000,en_commonsense:30000
M1=math_worked:220000,multistep:60000,sem_nli:57000,code_sol:14000,code_kod:60000,if_follow:97000
M2=en_sci_mcq:70000,en_multihop:30000,en_logic:30000
while kill -0 $1 2>/dev/null; do sleep 10; done
grep -a "^GEN2_DONE" $O/en500_N1.log >> $LOG; post $O/en500_N1.jsonl $M1; sleep 20
run K  $KT $MK NOMM=0 MAXTOK=3072
run N2 $NM $M2 NOMM=1 THINK=1 MAXTOK=6144
wait; echo "EN500_DONE $(date -u +%T)" >> $LOG
