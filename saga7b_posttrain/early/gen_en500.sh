#!/bin/bash
# English 500M-token balanced distillation mix (2026-11-26.
# Starts after the trimmed test queue (TCMP9_DONE). Three teacher phases (one model load each), all resumable via OUT.done:
#   : + en_howto / en_daily_qa / en_commonsense in K; KodCode problems (code_kod) in N1)
#   K  knowledge + reading + everyday knowledge, non-thinking: Qwen3.6-35B-A3B NVFP4 if its quality set is at least as good as Qwen3.8-27B NVFP4
#      (MMLU-Pro >= 64.3, number recall >= 97.0, name recall >= 87.5), else Qwen3.8-27B NVFP4      ~220M tokens
#   N1 Nemotron 3 Nano NVFP4 non-thinking: gold-checked math / multistep / NLI, code, IFEval-style    ~110M tokens
#   N2 Nemotron 3 Nano NVFP4 thinking (answers only): GPQA-style science MCQ, multi-hop, BBH-style   ~120M tokens
# After each phase (on NUMA node 1, overlapping the next phase): IFEval check, Math-Verify, per-task summary.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
V=/opt/vllm-q38b-venv/bin/python; VV=/opt/vllm-venv/bin/python; PIN="taskset -c 0-85,172-257"; CPU="taskset -c 86-171,258-343"
DI=/opt/saga_loop/distill; O=$DI/out; LOG=/opt/saga_loop/logs/gen_en500.log; mkdir -p $O; cd $DI
NM=/opt/saga_loop/dl/nemotron3_nano_30b_nvfp4; Q6=/opt/saga_loop/dl/qwen36_35b_a3b_nvfp4; Q27=/opt/saga_loop/dl/qwen38_27b_nvfp4
until grep -q TCMP9_DONE /opt/saga_loop/logs/teacher_cmp9.log 2>/dev/null; do sleep 15; done; sleep 20
KT=$(python3 - <<PY
import json
q = [json.loads(l[8:]) for l in open('/opt/saga_loop/logs/teacher_cmp9.log') if l.startswith('QUALITY ') and 'q36_nvfp4' in l]
ok = bool(q) and q[-1]['mmlu_pro'] >= 64.3 and q[-1]['rewrite_number_recall'] >= 97.0 and q[-1]['rewrite_name_recall'] >= 87.5
print('$Q6' if ok else '$Q27')
PY
)
MMK=$(python3 -c "import json; c=json.load(open('$KT/config.json')); print('0' if 'vision_config' in c else '1')")
echo "START $(date -u +%T) knowledge teacher=$KT NOMM=$MMK" >> $LOG
post() {  # out-file: IFEval check -> Math-Verify -> summary (CPU only)
  ( $CPU $VV $DI/verify_if.py $1 ${1%.jsonl}.v1.jsonl && $CPU $VV $DI/verify_math.py ${1%.jsonl}.v1.jsonl ${1%.jsonl}.ver.jsonl \
    && python3 /opt/saga_loop/code/probe_sum.py ${1%.jsonl}.ver.jsonl $2 $(basename $1) ) >> $LOG 2>&1 &
}
run() {  # tag teacher mix envs...
  local t=$1 d=$2 mix=$3; shift 3; echo "PHASE $t $(date -u +%T) teacher=$d mix=$mix $*" >> $LOG
  env TEACHER=$d INDEXER=0 MTP=0 KVFP8=1 MAXSEQS=1024 BATCHTOK=32768 INFLIGHT=4096 DROPS=1 "$@" $PIN $V distill_gen2_en.py \
      $O/en500_$t.jsonl $mix 41 > $O/en500_$t.log 2>&1 || echo "FAIL phase $t" >> $LOG
  grep -a "^GEN2_DONE" $O/en500_$t.log >> $LOG; post $O/en500_$t.jsonl $mix; sleep 20
}
MK=en_textbook:32000,en_qa:45000,en_notes:22000,en_mcq:45000,en_concepts:18000,en_reading:45000,en_howto:25000,en_daily_qa:25000,en_commonsense:30000
M1=math_worked:220000,multistep:60000,sem_nli:57000,code_sol:14000,code_kod:60000,if_follow:97000
M2=en_sci_mcq:70000,en_multihop:30000,en_logic:30000
run K  $KT $MK NOMM=$MMK MAXTOK=3072
run N1 $NM $M1 NOMM=1 MAXTOK=4096
run N2 $NM $M2 NOMM=1 THINK=1 MAXTOK=6144
wait; echo "EN500_DONE $(date -u +%T)" >> $LOG
