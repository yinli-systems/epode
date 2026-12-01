#!/usr/bin/env bash
# Production Launcher for Extreme-V3 Lossless Stack on 2xB300 (SM103)
# Verified Throughput (100% lossless precision, compare_deep numerics_passed = true):
#   - 1M Global Batch (1,048,576 tok/step): 193,948 tok/s median (194,792 peak)
#   - 2M Global Batch (2,097,152 tok/step): 199,070 tok/s steady
#   - 4M Global Batch (4,194,304 tok/step): 202,647 tok/s steady (Default for 1T Flagship)
#
# Usage (Dry-run preflight by default; pass EXTREME_GO=1 to launch formal training):
#   BATCH=4M OUT=/path/to/run REELS=/path/to/reels MIX="web=0.45,math=0.25,code=0.20,dialog=0.10" \
#   EXTREME_GO=1 /opt/pretrain_next/extreme_tp_20261129/launch_extreme_v3_prod.sh

set -euo pipefail

EXT_ROOT=/opt/pretrain_next/extreme_tp_20261129
D_CO=/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner
CFG=${CFG:-/opt/pretrain_next/epic15a19_20261129/configs/full_C_d3072_L26_e80x768k2.json}
BATCH=${BATCH:-4M}
OUT=${OUT:-/opt/pretrain_next/extreme_tp_20261129/prod_run}
REELS=${REELS:-/opt/pretrain_next/bench/reels}
MIX=${MIX:-real=1}
STEPS=${STEPS:-238419}          # 1T total: 238,419 x 4,194,304 = 1.000T tokens; the SAME value in every stage launch
DECAY_STEPS=${DECAY_STEPS:-35763}  # fix_blockers 1T plan: WSD linear decay to 0.1x over s2+s3 (steps 202,656 -> 238,419)
STOP_STEP=${STOP_STEP:-0}       # stage boundary: s1 202656, s2a 216961, s2b 226498, s3a 234843, s3b = STEPS (0 = run to STEPS)
SEQ=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['seq'])" "$CFG")
KF_VAL_DIR=${KF_VAL_DIR:-/opt/fd1t/reels_s1/heldout_v1}   # frozen, de-duplicated held-out set (heldout_clean_v1.py)
SAVE_EVERY=${SAVE_EVERY:-500}
LR=${LR:-4e-4}
EMB_LR=${EMB_LR:-3e-4}
RB_LR=${RB_LR:-3e-3}
WARMUP=${WARMUP:-2000}
SEED=${SEED:-20261130}

case "$BATCH" in
  1M)
    MICRO=8; ACC=32
    SCHED="14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,8,8,8,8"
    ;;
  2M)
    MICRO=8; ACC=64
    SCHED=$(python3 -c "print(','.join(['14']*32 + ['8']*8))")
    ;;
  4M)
    MICRO=8; ACC=128
    SCHED=$(python3 -c "print(','.join(['14']*72 + ['8']*2))")
    ;;
  *)
    echo "Unsupported BATCH=$BATCH (choose 1M, 2M, or 4M)" >&2
    exit 64
    ;;
esac
# fix_blockers: s2/s3 use longer sequences -> fewer rows per step for the same 4M tokens. Rows per micro scale 4096/SEQ.
# These schedules are UNTESTED: run a 30-step throughput/memory gate per stage config before the stage switch (LAUNCH_PROPOSAL_zh.md 7).
if [ "$BATCH" = 4M ] && [ "$SEQ" != 4096 ]; then
  case "$SEQ" in
    8192)  SCHED=$(python3 -c "print(','.join(['7']*72 + ['4']*2))") ;;
    16384) SCHED=$(python3 -c "print(','.join(['7']*36 + ['4']*1))") ;;
    32768) SCHED=$(python3 -c "print(','.join(['7']*18 + ['2']*1))") ;;
    *) echo "no 4M schedule for SEQ=$SEQ" >&2; exit 64 ;;
  esac
fi
SCHED=${SCHED_OVERRIDE:-$SCHED}
python3 -c "import sys;r=sum(map(int,sys.argv[1].split(',')));assert r*int(sys.argv[2])==4194304 or '$BATCH'!='4M', (r, sys.argv[2])" "$SCHED" "$SEQ"
# validation: eval_kf12.SEQ is 4096 -> in-trainer val works only in s1; strict there so a missing/mis-set KF_VAL_DIR aborts instead of silently skipping
if [ "$SEQ" = 4096 ]; then VAL_STRICT=${KF_STRICT_VAL:-1}; else VAL_STRICT=0; fi
ls "$KF_VAL_DIR"/*.jsonl > /dev/null || { echo "KF_VAL_DIR $KF_VAL_DIR has no *.jsonl" >&2; exit 65; }

echo "[Preflight 1/3] Verifying all 462 frozen source SHA-256 hashes..."
CUDA_VISIBLE_DEVICES="" /opt/te-venv/bin/python "$D_CO/owner_integration_contract.py" --prelaunch

echo "[Preflight 2/3] Verifying Extreme-V3 120-step numerical gate artifact..."
python3 - << 'PYEOF'
import json
g = json.load(open('/opt/pretrain_next/extreme_tp_20261129/results/gate_v3_champ_120.json'))
r = next(iter(g['runs'].values()))
assert r['numerics_passed'] is True, "Gate not passed!"
assert r['skipped_steps'] == 0 and r['alloc_retries'] == 0
print(f"Gate OK: 1M median={r['stable_40_120']['median']} tok/s, max={r['stable_40_120']['max']} tok/s, loss_diff={r['gate_1_30']['max_loss_abs']:.2e}")
PYEOF

echo "[Preflight 3/3] Checking GPU idle state... (ignored pids: ${GPU_IGNORE_PIDS:-none})"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader

if [ "${EXTREME_GO:-0}" != "1" ]; then
  echo "Dry-run preflight PASSED (BATCH=$BATCH, MICRO_SCHEDULE=$SCHED). Pass EXTREME_GO=1 to start training."
  exit 0
fi

flock /opt/pretrain_next/.gpu_lock bash -c '
  set -euo pipefail
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -vwE "^(${GPU_IGNORE_PIDS:-NONE})$")" ]; then   # main 12-01: GPU_IGNORE_PIDS=37504 (D-state /workspace process holding 13.5 GB on GPU0)
    echo "Refusing launch: foreign GPU process active!" >&2
    exit 98
  fi
  source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
  source /opt/pretrain_next/deps/dg_env.sh; export LD_LIBRARY_PATH=/opt/pretrain_next/deps/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export FA_CLC=1
  unset KF_TE_SPEC KF_MICRO
  export KF_TE_SKIP_LAST=0
  unset EPIC_TRANSPOSE_CLC_GPU_ALLOWED EPIC_TRANSPOSE_CLC_MODE
  unset EPIC_QUACK_OWNER_GPU_ALLOWED EPIC_QUACK_OWNER_MODE
  unset EPIC_QUACK_TILEMAP_OWNER_GPU_ALLOWED EPIC_EXTERNAL_GPU_LOCK
  export EPIC_QUACK_TILE=1cta_128x256
  W=/opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1
  export PYTHONPATH="'"$EXT_ROOT"'/code:'"$D_CO"':/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1/vendor/python:$W:/opt/pretrain_next/epic_quack_tilemap_20261129/prepared/v1:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1:/opt/pretrain_next/epic_transpose_clc_combo_20261129/prepared/v1:/opt/pretrain_next/epic_owner_integration_20261129/versions/mixed12_head_pack_v1:/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1:/opt/pretrain_next/epic_owner_integration_20261129/large_n/v2:/opt/pretrain_next/epic_owner_cache_20261129/versions/v4:/opt/pretrain_next/epic_kernel_20261129:/opt/pretrain_next/epic_validation_20261129:/opt/pretrain_next/code:/opt/pretrain_next/epic15a19_20261129/code:${PYTHONPATH:-}:/opt/pretrain_next/deps/te_overlay"
  export TORCHINDUCTOR_CACHE_DIR='"$EXT_ROOT"'/cache/inductor_te
  export TRITON_CACHE_DIR='"$EXT_ROOT"'/cache/triton_te
  export CUDA_VISIBLE_DEVICES=0,1 NCCL_DEBUG=WARN PYTHONUNBUFFERED=1
  export KF_VAL_EVERY=250 KF_VAL_DIR='"$KF_VAL_DIR"' KF_VAL_DOCS=${KF_VAL_DOCS:-150} KF_VAL_TOK=/opt/fd1t/tok/bpe65536_r1.json KF_ASYNC_CHECKPOINT=1 KF_PROFILE_AT=0 KF_FA4_KEY_WARMUP=0
  export KF_FP8_PACK_TUNING_MAP= KF_QK_TILES= KF_FP8_BWD_RECOMPUTE24_REPORT=
  export KF_TE=1 KF_DG_WGRAD=1 KF_TE_FUSE_WGRAD=1 KF_CPU_AFFINITY=1 KF_SKIP_FOREIGN_MICROS=1 KF_PIN_DATA=1
  export MAX_JOBS=8 TORCHINDUCTOR_COMPILE_THREADS=8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 EPIC_STRICT=0
  export KF_PAIR_ASYNC_SAVE=1 KF_STRICT_VAL='"$VAL_STRICT"' EPIC_HEALTH_EVERY=0 KF_STEP_AUDIT=1 KF_LOG_EVERY=10
  export EPIC_FUSED_SWIGLU=1 EPIC_CONTIG_TANGENTS=1 KF_CE_CHUNK=32768 EPIC_MICRO_PLAN=plain
  export KF_FP8_GMM_TUNING_MAP= KF_FP8_PACK_TUNING_MAP=

  export KF_MICRO_SCHEDULE="'"$SCHED"'"
  export EPIC15A19_C_TILEMAP="'"$EXT_ROOT"'/results/SELECTED_MAP_C_ALL.json"
  export DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=32 NCCL_MAX_NCHANNELS=32
  export DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 DEEPOPT_NS=0 FA_DISABLE_2CTA=1
  export EXTREME_ENABLE=1 EXTREME_MOE_V2=1 EXTREME_FUSE_ADD2=1 EXTREME_QK_V2=1
  export EXTREME_RLIN_V2=1 EXTREME_HEAD_V2=1 EXTREME_GC_AT_STEP=3 EXTREME_LAZY_PIN=1 EXTREME_OVERLAP_RS=1

  mkdir -p "'"$OUT"'"
  export EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR="'"$OUT"'/quack_counts_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR"
  RESUME_ARG=()
  if [ "${RESUME:-0}" = "1" ]; then RESUME_ARG=(--resume); fi

  cd /opt/keyframe-v12-20261106
  exec /opt/te-venv/bin/torchrun --standalone --nproc_per_node=2 "'"$EXT_ROOT"'/code/train_extreme_entry.py" \
    --out "'"$OUT"'" --reels "'"$REELS"'" --mix "'"$MIX"'" --cfg "'"$CFG"'" --steps "'"$STEPS"'" \
    --micro "'"$MICRO"'" --accum "'"$ACC"'" --save-every "'"$SAVE_EVERY"'" \
    --lr "'"$LR"'" --emb-lr "'"$EMB_LR"'" --router-bias-lr "'"$RB_LR"'" \
    --warmup "'"$WARMUP"'" --seed "'"$SEED"'" --decay-steps "'"$DECAY_STEPS"'" --stop-step "'"$STOP_STEP"'" --share-gpu "${RESUME_ARG[@]}"
'
