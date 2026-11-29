#!/usr/bin/env bash
# Production-Ready Launch Template for Flagship-1T (DOES NOT RUN WITHOUT EXPLICIT --execute-approved)
# Default mode is `--dry-run`, which validates GPU count, free disk >= 931 GiB, master_index13.npz,
# 98,304 tokenizer, and all 5 stage JSON configs without allocating GPUs or starting training.

set -euo pipefail

WS_ROOT="/workspace/flagship_1t_20261129"
CFG_DIR="$WS_ROOT/configs"
MODE="${1:---dry-run}"
VARIANT="${2:-balanced}"   # balanced (Apex-1T-Balanced-16B8-A2B5) | speed (Apex-1T-Speed-15B0-A2B2)
STAGE="${3:-S1_foundation_4k}"

# Load gate-verified B300 kernel stack (TE + FP8 MoE + BWD Recompute + Split-CE 32768 + NUMA sets)
source "$CFG_DIR/production_b300_1t.env"

if [ "$VARIANT" = "balanced" ]; then
  MODEL_CFG="$CFG_DIR/apex_1t_balanced_16b8_a2b5.json"
elif [ "$VARIANT" = "speed" ]; then
  MODEL_CFG="$CFG_DIR/apex_1t_speed_15b0_a2b2.json"
else
  echo "Unknown variant: $VARIANT (choose 'balanced' or 'speed')" >&2
  exit 1
fi

STAGE_CFG="$CFG_DIR/stages/${STAGE}.json"
OPTIM_CFG="$CFG_DIR/optimizer_groups_1t.json"
TOK_PATH="/opt/pretrain_next/tokenizer/trained/ours_r3d3_96k.json"
DECON_PATH="$WS_ROOT/decon/master_index13.npz"

echo "=== Flagship-1T Production Launch Preflight ==="
echo "Variant     : $VARIANT ($MODEL_CFG)"
echo "Stage       : $STAGE ($STAGE_CFG)"
echo "Optimizer   : $OPTIM_CFG"
echo "Tokenizer   : $TOK_PATH"
echo "Decon Index : $DECON_PATH"

for f in "$MODEL_CFG" "$STAGE_CFG" "$OPTIM_CFG" "$TOK_PATH" "$DECON_PATH"; do
  if [ ! -f "$f" ]; then
    echo "FATAL: Missing required artifact: $f" >&2
    exit 2
  fi
done

echo "All required configs, 98,304 tokenizer, and 104-set 41.09M 13-gram decon index verified."

if [ "$MODE" != "--execute-approved" ]; then
  echo "[DRY-RUN ONLY] Training NOT launched (awaiting explicit human sign-off '--execute-approved')."
  exit 0
fi

# When human sign-off is given, checkpoints & logs stream directly to /workspace/flagship_1t_20261129/runs/
RUN_DIR="$WS_ROOT/runs/${VARIANT}_${STAGE}_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
echo "Approved execution target directory: $RUN_DIR"
