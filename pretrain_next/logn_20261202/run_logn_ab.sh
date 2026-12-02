#!/bin/bash
# logn A/B (2026-12-02): T1/T2 4K off/on (must be bit-identical), T3/T4 16K (s2b cfg) off/on (no NaN, sane loss, same speed).
# Uses the existing isolated runner (gpu lock, /dev/shm outputs, --no-save). GPU0's stuck PID 37504 ignored as in production.
export GPU_IGNORE_PIDS=37504
R=/opt/pretrain_next/extreme_tp_20261129/code/run_extreme_2gpu.sh; L=/opt/pretrain_next/logn_20261202/ab.log; mkdir -p /opt/pretrain_next/logn_20261202
S16=/opt/fd1t/code/fix_blockers/launch_1t/full_C_d3072_L26_e80x768k2_s2b_mid_16k.json
run(){ n=$1; shift; echo "$(date -u +%T) start $n" >> $L; bash $R "$@" KF_LOG_EVERY=1 >> $L 2>&1; echo "$(date -u +%T) rc=$? $n" >> $L; }
run logn_T1_4k_off logn_T1_4k_off 8 32 20
run logn_T2_4k_on  logn_T2_4k_on  8 32 20 EXTREME_LOGN_BASE=4096
EXT_CFG=$S16 run logn_T3_16k_off logn_T3_16k_off 2 16 12
EXT_CFG=$S16 run logn_T4_16k_on  logn_T4_16k_on  2 16 12 EXTREME_LOGN_BASE=4096
echo AB_DONE >> $L
