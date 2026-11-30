#!/bin/bash
# deepopt: NCCL env variants for the step-boundary collectives (tools/nccl_bench.py). Run inside gpu_run.sh (lock held).
source /opt/pretrain_next/deps/dg_env.sh
export CUDA_VISIBLE_DEVICES=0,1 NCCL_DEBUG=WARN
cd /opt/pretrain_next/epic15a19_20261129/deepopt/tools
run() { tag=$1; shift; env "$@" timeout 240 /opt/te-venv/bin/torchrun --standalone --nproc_per_node=2 nccl_bench.py $tag 2>&1 | grep nccl_bench; }
run default
run simple NCCL_PROTO=Simple
run ch32 NCCL_MIN_NCHANNELS=32 NCCL_MAX_NCHANNELS=32
run simple_ch32 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=32 NCCL_MAX_NCHANNELS=32
run simple_ch64 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=64 NCCL_MAX_NCHANNELS=64
run ll128 NCCL_PROTO=LL128
