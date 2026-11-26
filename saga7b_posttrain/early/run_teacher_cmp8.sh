#!/bin/bash
# Quality of the remaining teacher candidates for the quality-critical English knowledge tasks (2026-11-26): Qwen3.8-27B NVFP4
# (non-thinking) and Nemotron 3 Nano in thinking mode, same 600-item set. Starts after run_teacher_cmp7b.sh (TCMP7_DONE).
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/opt/vllm-q38b-venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=0
V=/opt/vllm-q38b-venv/bin/python; PIN="taskset -c 0-85,172-257"; LOG=/opt/saga_loop/logs/teacher_cmp8.log; cd /opt/saga_loop/code
until grep -q TCMP7_DONE /opt/saga_loop/logs/teacher_cmp7.log 2>/dev/null; do sleep 15; done; sleep 30
echo "RUN quality q27nvfp4" >> $LOG; KVFP8=1 $PIN $V teacher_quality.py /opt/saga_loop/dl/qwen38_27b_nvfp4 q27nvfp4 >> $LOG 2>&1 || echo "FAIL q27nvfp4" >> $LOG; sleep 20
echo "RUN quality nemo think" >> $LOG; NOMM=1 KVFP8=1 THINK=1 MAXTOK=8192 MAXLEN=12288 $PIN $V teacher_quality.py /opt/saga_loop/dl/nemotron3_nano_30b_nvfp4 nemo_think >> $LOG 2>&1 || echo "FAIL nemo think" >> $LOG
echo TCMP8_DONE >> $LOG
