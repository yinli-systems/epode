#!/bin/bash
# Optimisation sweep for the FP4 training benchmark (2026-11-26). Starts after the MoE queue (MOE_BENCH_DONE).
V=/opt/te-venv; S=$V/lib/python3.12/site-packages/nvidia
export CUDA_HOME=/usr/local/cuda-13.0 CUDA_PATH=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH CUDNN_PATH=$S/cudnn CUDNN_HOME=$S/cudnn LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:$S/cudnn/lib:$S/cublas/lib:$LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /opt/saga_loop/code; LOG=/opt/saga_loop/logs/fp4_opt.log
until grep -q MOE_BENCH_DONE /opt/saga_loop/logs/fp4_bench.log; do sleep 20; done
run() { echo "RUN $*" >> $LOG; env $1 taskset -c 0-85,172-257 $V/bin/python fp4_train_bench2.py $2 $3 $4 $5 >> $LOG 2>&1 || echo "FAIL $*" >> $LOG; }
# dense 7B: grad accumulation (weight-quant cache + 1 AdamW per 8 micro), bf16 loss, bigger micro
run "ACC=8 LOSS=fp32"  dense nvfp4 32 4
run "ACC=8 LOSS=bf16"  dense nvfp4 32 4
run "ACC=4 LOSS=bf16"  dense nvfp4 32 8
run "ACC=8 LOSS=bf16"  dense fp8   32 4
run "ACC=8 LOSS=bf16"  dense bf16  32 4
# MoE 20B-A3B: same optimisations, two depths for the per-layer slope
for nl in 6 12; do for p in bf16 fp8 nvfp4; do run "ACC=8 LOSS=bf16" moe $p $nl 4; done; done
echo OPT_BENCH_DONE >> $LOG
