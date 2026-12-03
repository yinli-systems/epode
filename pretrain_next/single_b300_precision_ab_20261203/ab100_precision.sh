#!/bin/bash
# ab100_precision.sh.
# The other session's single-GPU report recommends MODE=nvfp4_sm103 (128.9K tok/s) and calls it loss-identical to lossless, but its own
# 30-step gate failed (numerics_passed=false, max |dloss| 8.4e-3 vs 1.3e-4 for lossless). This runs the three precision modes for 100 steps
# each on the SAME data stream (bench reels, seed 20261106, 1M tokens/step, LR warm-up to the 4e-4 peak at step 100 = the regime where
# precision problems show), through the other session's own harness run_1gpu.sh (--no-save, outputs in /dev/shm, nothing written to
# /workspace). Only the precision switches differ (taken from its launch_extreme_1gpu_prod.sh); offloading is bit-exact by its design.
# My own files live in /opt/ab100_20261203; the harness's log copies land in /opt/extreme_1gpu_20261203/logs/ab100_*.log.jsonl.
EXT=/opt/extreme_1gpu_20261203; H=$EXT/code/run_1gpu.sh; L=/opt/ab100_20261203/ab100.log; mkdir -p /opt/ab100_20261203
BASE=("ENTRY=$EXT/code/train_1gpu_extreme_entry.py" "EPIC15A19_C_TILEMAP=$EXT/configs/SELECTED_MAP_C_1GPU.json"
  "DEEPOPT_FUSED_TQ=1" "DEEPOPT_FORK=1" "DEEPOPT_ROUTE=1" "DEEPOPT_RPOST=1" "DEEPOPT_ATTN=1" "DEEPOPT_NS=0" "FA_DISABLE_2CTA=1"
  "EXTREME_MOE_V2=1" "EXTREME_FUSE_ADD2=1" "EXTREME_QK_V2=1" "EXTREME_RLIN_V2=1" "EXTREME_UNMASKED_SWIGLU=1" "EXTREME_DIRECT_QUACK=1"
  "EXTREME_FAST_GNORM=1" "EXTREME_FUSE_QGKV=0" "EXTREME_GC_AT_STEP=2" "EXTREME_LAZY_PIN=1" "EXTREME_FAST_MASKS=1" "EXTREME_FAST_DATA=0"
  "EXTREME_OFFLOAD_MOM=1" "KF_LOG_EVERY=5" "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
echo "$(date -u +%FT%TZ) start" >> $L
for mode in lossless ultra_mxfp8 nvfp4_sm103; do
  case $mode in
    lossless)    P=("EXTREME_TE_SPEC=" "EXTREME_MXFP8_HEAD=0" "EXTREME_MUFU_CE=0" "EXTREME_FP8_WGRAD=0" "EXTREME_OFFLOAD_3D_MASTERS=16");;
    ultra_mxfp8) P=("EXTREME_TE_SPEC=qg=mxfp8,kv=mxfp8,o=mxfp8,sw13=mxfp8,sw2=mxfp8,dw13=mxfp8,dw2=mxfp8" "EXTREME_MXFP8_HEAD=1" "EXTREME_MUFU_CE=1" "EXTREME_FP8_WGRAD=1" "EXTREME_OFFLOAD_3D_MASTERS=12");;
    nvfp4_sm103) P=("EXTREME_TE_SPEC=qg=nvfp4,kv=nvfp4,o=nvfp4,sw13=nvfp4,sw2=nvfp4,dw13=nvfp4,dw2=nvfp4" "EXTREME_MXFP8_HEAD=1" "EXTREME_MUFU_CE=1" "EXTREME_FP8_WGRAD=1" "EXTREME_OFFLOAD_3D_MASTERS=0");;
  esac
  echo "$(date -u +%FT%TZ) run ab100_$mode" >> $L
  bash $H ab100_$mode 16 16 100 "${P[@]}" "${BASE[@]}"; echo "$(date -u +%FT%TZ) ab100_$mode rc=$?" >> $L
done
echo "$(date -u +%FT%TZ) AB100_DONE" >> $L
