#!/bin/bash
# Round 3 (2026-11-26): MoE-specific optimisations (device-side expert splits, bigger micro) + nsys profile of dense NVFP4.
V=/opt/te-venv; S=$V/lib/python3.12/site-packages/nvidia
export CUDA_HOME=/usr/local/cuda-13.0 CUDA_PATH=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH CUDNN_PATH=$S/cudnn CUDNN_HOME=$S/cudnn LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:$S/cudnn/lib:$S/cublas/lib:$LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /opt/saga_loop/code; LOG=/opt/saga_loop/logs/fp4_opt3.log
until grep -q OPT_BENCH_DONE /opt/saga_loop/logs/fp4_opt.log; do sleep 20; done
run() { echo "RUN $*" >> $LOG; env $1 taskset -c 0-85,172-257 $V/bin/python fp4_train_bench3.py $2 $3 $4 $5 >> $LOG 2>&1 || echo "FAIL $*" >> $LOG; }
for p in bf16 nvfp4; do run "ACC=8 LOSS=bf16 SPLITS=tensor GROUPS=1" moe $p 6 4; done
for p in bf16 nvfp4; do run "ACC=2 LOSS=bf16" moe $p 6 16; done
for p in bf16 nvfp4; do run "ACC=2 LOSS=bf16" moe $p 12 16; done
# nsys: dense NVFP4, 8 layers, kernel summary (process exits on its own; no --duration)
ACC=4 LOSS=bf16 taskset -c 0-85,172-257 nsys profile -t cuda,nvtx --kill none -f true -o /opt/saga_loop/logs/nsys_dense_fp4 $V/bin/python fp4_train_bench3.py dense nvfp4 8 8 >> $LOG 2>&1
nsys stats -q --report cuda_gpu_kern_sum --format csv -o /opt/saga_loop/logs/nsys_dense_fp4 /opt/saga_loop/logs/nsys_dense_fp4.nsys-rep >> $LOG 2>&1
echo OPT3_DONE >> $LOG
