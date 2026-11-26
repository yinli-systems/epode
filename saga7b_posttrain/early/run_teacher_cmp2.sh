#!/bin/bash
# Qwen3.8-27B-FP8 as distillation teacher, speed-to-the-limit sweep + quality, vs Flash-Next-NVFP4 (2026-11-26)
# 做到极致加速"). Generation must be paused before; it is resumed (still Flash-Next) at the end.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
V=/opt/vllm-q38b-venv/bin/python; PIN="taskset -c 0-85,172-257"; LOG=/opt/saga_loop/logs/teacher_cmp2.log; cd /opt/saga_loop/code
Q=/opt/saga_loop/dl/qwen38_27b_fp8; F=/opt/saga_loop/dl/qwen38_flash_next_nvfp4
b() { echo "RUN $*" >> $LOG; env "$@" $PIN $V teacher_bench.py >> $LOG 2>&1 || echo "FAIL $*" >> $LOG; }
b D=$Q TAG=q27_m0 MTP=0 KVFP8=1
b D=$Q TAG=q27_m1 MTP=1 KVFP8=1
b D=$Q TAG=q27_m3 MTP=3 KVFP8=1
b D=$Q TAG=q27_m3_cg ASYNC=1 CGMAX=1024 MTP=3 KVFP8=1
b D=$Q TAG=q27_m3_big ASYNC=1 CGMAX=2048 MAXSEQS=2048 BATCHTOK=65536 MTP=3 KVFP8=1
echo "RUN quality q27fp8" >> $LOG
KVFP8=1 $PIN $V teacher_quality.py $Q q27fp8 >> $LOG 2>&1 || echo "FAIL q27 quality" >> $LOG
b D=$F TAG=flash_nvfp4_m1 MTP=1 KVFP8=1 INDEXER=1
echo TCMP2_DONE >> $LOG
cd /opt/saga_loop/distill; cp -p out/gen_A.log out/gen_A.log.prev_$(date -u +%H%M); setsid nohup bash run_gen.sh >> run_gen.log 2>&1 < /dev/null &
echo "GEN_RESUMED $(date -u +%T)" >> $LOG
