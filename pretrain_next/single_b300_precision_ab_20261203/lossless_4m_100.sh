#!/bin/bash
# lossless_4m_100.sh.
# The fastest LOSSLESS single-GPU config (the other session's launcher preset lossless:4M = micro 16 x 64, momentum + 16 expert masters
# offloaded bit-exactly) for 100 steps at the flagship's 4M batch: steady-state throughput and stability over a longer run. Same harness and
# switches as ab100_precision.sh's lossless run (--no-save, /dev/shm, bench reels, nothing written to /workspace).
EXT=/opt/extreme_1gpu_20261203; L=/opt/ab100_20261203/ab100.log
BASE=("ENTRY=$EXT/code/train_1gpu_extreme_entry.py" "EPIC15A19_C_TILEMAP=$EXT/configs/SELECTED_MAP_C_1GPU.json"
  "DEEPOPT_FUSED_TQ=1" "DEEPOPT_FORK=1" "DEEPOPT_ROUTE=1" "DEEPOPT_RPOST=1" "DEEPOPT_ATTN=1" "DEEPOPT_NS=0" "FA_DISABLE_2CTA=1"
  "EXTREME_MOE_V2=1" "EXTREME_FUSE_ADD2=1" "EXTREME_QK_V2=1" "EXTREME_RLIN_V2=1" "EXTREME_UNMASKED_SWIGLU=1" "EXTREME_DIRECT_QUACK=1"
  "EXTREME_FAST_GNORM=1" "EXTREME_FUSE_QGKV=0" "EXTREME_GC_AT_STEP=2" "EXTREME_LAZY_PIN=1" "EXTREME_FAST_MASKS=1" "EXTREME_FAST_DATA=0"
  "EXTREME_OFFLOAD_MOM=1" "KF_LOG_EVERY=5" "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
  "EXTREME_TE_SPEC=" "EXTREME_MXFP8_HEAD=0" "EXTREME_MUFU_CE=0" "EXTREME_FP8_WGRAD=0" "EXTREME_OFFLOAD_3D_MASTERS=16")
echo "$(date -u +%FT%TZ) run lossless_4M_100" >> $L
bash $EXT/code/run_1gpu.sh lossless_4M_100 16 64 100 "${BASE[@]}"; echo "$(date -u +%FT%TZ) lossless_4M_100 rc=$?" >> $L
echo "$(date -u +%FT%TZ) LOSSLESS4M_DONE" >> $L
