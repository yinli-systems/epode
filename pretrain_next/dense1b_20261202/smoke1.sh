#!/bin/bash
D=/opt/pretrain_next/dense1b_20261202
exec flock -n /opt/pretrain_next/.gpu_lock bash $D/run_dense1b.sh smoke_bf16 60 16 8 NOSAVE=1 KF_TIMING_AT=40
