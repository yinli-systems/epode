#!/bin/bash
# Teacher queue v4 (2026-11-26: after bench pid $1 finishes,
# 12-s steady-state Nsight Systems captures of Qwen3.8-27B FP8 and NVFP4 (same light settings as run_prof3.sh: CUDA+NVTX, node-level
# graph trace, app left running), breakdowns, then the rest of the speed sweep (MTP 1: MTP 3 gave nothing), quality, Flash-Next
# reference; resumes generation (still Flash-Next) at the end.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
V=/opt/vllm-q38b-venv/bin/python; PIN="taskset -c 0-85,172-257"; LOG=/opt/saga_loop/logs/teacher_cmp2.log; O=/opt/saga_loop/logs/prof5
cd /opt/saga_loop/code; Q=/opt/saga_loop/dl/qwen38_27b_fp8; N=/opt/saga_loop/dl/qwen38_27b_nvfp4; F=/opt/saga_loop/dl/qwen38_flash_next_nvfp4
while kill -0 $1 2>/dev/null; do sleep 5; done
b() { echo "RUN $*" >> $LOG; env "$@" $PIN $V teacher_bench.py >> $LOG 2>&1 || echo "FAIL $*" >> $LOG; }
p() {  # name delay env...
  local n=$1 dl=$2; shift 2; echo "PROF $n $*" >> $LOG
  env "$@" $PIN nsys profile -t cuda,nvtx -s none --cpuctxsw=none --trace-fork-before-exec=true --cuda-graph-trace=node --kill none \
      --delay $dl --duration 12 -f true --export sqlite -o $O/$n $V teacher_bench.py >> $LOG 2>&1 || echo "FAIL prof $n" >> $LOG
  NONVTX=1 taskset -c 86-171 $V nsys_breakdown.py $O/$n.sqlite $n >> $LOG 2>&1
}
p vllm_q27fp8   150 D=$Q TAG=prof_q27fp8 MTP=1 KVFP8=1
p vllm_q27nvfp4 150 D=$N TAG=prof_q27nvfp4 MTP=1 KVFP8=1
b D=$N TAG=q27n_m0 MTP=0 KVFP8=1
b D=$N TAG=q27n_m1 MTP=1 KVFP8=1
b D=$N TAG=q27n_m1_cg ASYNC=1 CGMAX=1024 MTP=1 KVFP8=1
b D=$N TAG=q27n_m1_big ASYNC=1 CGMAX=2048 MAXSEQS=2048 BATCHTOK=65536 MTP=1 KVFP8=1
for t in "$Q q27fp8" "$N q27nvfp4"; do echo "RUN quality $t" >> $LOG; KVFP8=1 $PIN $V teacher_quality.py $t >> $LOG 2>&1 || echo "FAIL quality $t" >> $LOG; done
b D=$F TAG=flash_nvfp4_m1 MTP=1 KVFP8=1 INDEXER=1
echo TCMP2_DONE >> $LOG
cd /opt/saga_loop/distill; cp -p out/gen_A.log out/gen_A.log.prev_$(date -u +%H%M); setsid nohup bash run_gen.sh >> run_gen.log 2>&1 < /dev/null &
echo "GEN_RESUMED $(date -u +%T)" >> $LOG
