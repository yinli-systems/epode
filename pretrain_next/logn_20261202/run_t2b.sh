#!/bin/bash
export GPU_IGNORE_PIDS=37504
bash /opt/pretrain_next/extreme_tp_20261129/code/run_extreme_2gpu.sh logn_T2b_4k_on 8 32 20 EXTREME_LOGN_BASE=4096 KF_LOG_EVERY=1 >> /opt/pretrain_next/logn_20261202/ab.log 2>&1
echo T2B_DONE >> /opt/pretrain_next/logn_20261202/ab.log
