#!/bin/bash
export GPU_IGNORE_PIDS=37504
bash /opt/pretrain_next/extreme_tp_20261129/code/run_extreme_2gpu.sh logn_T1b_4k_off 8 32 20 KF_LOG_EVERY=1 >> /opt/pretrain_next/logn_20261202/ab.log 2>&1
echo T1B_DONE >> /opt/pretrain_next/logn_20261202/ab.log
