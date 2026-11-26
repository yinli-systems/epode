#!/bin/bash
# Qwen3.8-27B-FP8 vs Qwen3.8-Flash-Next-NVFP4 as distillation teacher (2026-11-26): throughput with production engine settings
# and the fixed 600-item quality set. Generation must be paused before; it is resumed (still Flash-Next) at the end.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
V=/opt/vllm-q38b-venv/bin/python; PIN="taskset -c 0-85,172-257"; LOG=/opt/saga_loop/logs/teacher_cmp.log; cd /opt/saga_loop/code
Q=/opt/saga_loop/dl/qwen38_27b_fp8; F=/opt/saga_loop/dl/qwen38_flash_next_nvfp4
for m in 0 1 3; do env D=$Q TAG=q27_mtp$m MTP=$m KVFP8=1 $PIN $V teacher_bench.py >> $LOG 2>&1 || echo "FAIL q27 mtp$m" >> $LOG; done
$PIN $V q38_quality.py $Q q27fp8 >> $LOG 2>&1 || echo "FAIL q27 quality" >> $LOG
env D=$F TAG=flash_nvfp4_mtp1 MTP=1 KVFP8=1 INDEXER=1 $PIN $V teacher_bench.py >> $LOG 2>&1 || echo "FAIL flash bench" >> $LOG
echo TCMP_DONE >> $LOG
cd /opt/saga_loop/distill; cp -p out/gen_A.log out/gen_A.log.prev_$(date -u +%H%M); setsid nohup bash run_gen.sh >> run_gen.log 2>&1 < /dev/null &
echo "GEN_RESUMED $(date -u +%T)" >> $LOG
