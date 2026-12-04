#!/bin/bash
# launch_lossless_4M.sh — SINGLE B300 training of the flagship model (full_C_d3072_L26_e80x768k2, 15,124,436,505 params) in the
# LOSSLESS precision mode, 4M tokens/step (micro 16 x 64; momentum + 16 expert fp32 masters offloaded to pinned host RAM bit-exactly).
# This is the only single-GPU mode that keeps the flagship's numerics (MXFP8 / NVFP4 modes lose loss, see README_zh.md).
# Measured 2026-12-03/04 on 1x B300 (pod vm9dd80ekk5quz): median 102.5K tok/s (101.4-102.8K), 0 skipped steps, 0 alloc retries, peak 261.3 GiB over 100 steps.
#
# Usage (dry-run preflight unless EXTREME_GO=1):
#   OUT=/opt/<run_dir> REELS=<reels dir> MIX="<domain=weight,...>" [STEPS=238419] [WARMUP=2000] [SAVE_EVERY=500] [RESUME=1] \
#   EXTREME_GO=1 bash launch_lossless_4M.sh
# OUT must be on local /opt: a checkpoint is ~180 GB and writing it to /workspace (geesefs) would jam the mount.
# Needs the same environment as the flagship pod (te-venv, /opt/pretrain_next, /opt/b300-deepopt-20261120-0830, /opt/keyframe-v12-20261106)
# plus /opt/extreme_1gpu_20261203 from setup tarball (see README_zh.md).
set -euo pipefail
: "${OUT:?set OUT to a local /opt path}"; case "$OUT" in /workspace*) echo "OUT must not be on /workspace"; exit 2;; esac
: "${REELS:?set REELS (training data reels dir)}"; : "${MIX:?set MIX (domain=weight list)}"
export MODE=lossless BATCH=4M OUT REELS MIX
exec bash /opt/extreme_1gpu_20261203/code/launch_extreme_1gpu_prod.sh
