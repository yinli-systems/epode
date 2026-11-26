#!/bin/bash
# Teacher queue v5 (2026-11-26: after bench pid $1 (Qwen3.8-27B NVFP4, MTP 0) ends,
# test nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4: standard throughput, a production-pipeline probe on the real task mix
# (same items/seed as a Flash-Next probe: per-task kept rate, drop reasons, out tok/s), the quality set; then resume generation
# (still Flash-Next). The model card lists no Chinese support, so the zh tasks are the thing to watch.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
V=/opt/vllm-q38b-venv/bin/python; PIN="taskset -c 0-85,172-257"; LOG=/opt/saga_loop/logs/teacher_cmp5.log; cd /opt/saga_loop/code
NM=/opt/saga_loop/dl/nemotron3_nano_30b_nvfp4; F=/opt/saga_loop/dl/qwen38_flash_next_nvfp4; DI=/opt/saga_loop/distill
while kill -0 $1 2>/dev/null; do sleep 5; done; sleep 30          # let the previous engine release its GPU memory
b() { echo "RUN $*" >> $LOG; env "$@" $PIN $V teacher_bench.py >> $LOG 2>&1 || echo "FAIL $*" >> $LOG; sleep 20; }
MIX=en_textbook:800,en_notes:400,en_mcq:400,math_worked:800,zh_textbook:800,zh_qa:400,zh_notes:400
probe() {  # tag teacher env...
  local t=$1 d=$2; shift 2; echo "PROBE $t" >> $LOG
  (cd $DI && env TEACHER=$d MAXTOK=2048 MAXSEQS=1024 BATCHTOK=32768 INFLIGHT=4096 KVFP8=1 "$@" $PIN $V distill_gen2_any.py probe_$t.jsonl $MIX 31) \
      > $DI/probe_$t.log 2>&1 || echo "FAIL probe $t" >> $LOG
  grep -a "^GEN2" $DI/probe_$t.log | tail -1 >> $LOG
  python3 -c "
import json, collections
k = collections.Counter(json.loads(l).get('task') for l in open('$DI/probe_$t.jsonl'))
n = dict(en_textbook=800, en_notes=400, en_mcq=400, math_worked=800, zh_textbook=800, zh_qa=400, zh_notes=400)
print('PROBEKEPT $t', json.dumps({x: f'{k.get(x, 0)}/{n[x]} = {100 * k.get(x, 0) / n[x]:.0f}%' for x in n}))" >> $LOG 2>&1
  sleep 20
}
b D=$NM TAG=nemo_m0 MTP=0 KVFP8=1 NOMM=1
b D=$NM TAG=nemo_m0_big MTP=0 KVFP8=1 NOMM=1 MAXSEQS=2048 BATCHTOK=65536
probe nemo $NM MTP=0 NOMM=1 INDEXER=0
echo "RUN quality nemo" >> $LOG; NOMM=1 KVFP8=1 $PIN $V teacher_quality.py $NM nemo_nvfp4 >> $LOG 2>&1 || echo "FAIL quality nemo" >> $LOG; sleep 20
probe flash $F MTP=1
echo TCMP5_DONE >> $LOG
cd $DI; cp -p out/gen_A.log out/gen_A.log.prev_$(date -u +%H%M); setsid nohup bash run_gen.sh >> run_gen.log 2>&1 < /dev/null &
echo "GEN_RESUMED $(date -u +%T)" >> $LOG
