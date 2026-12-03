#!/bin/bash
# LAUNCH_FLAGSHIP_1T.sh (flagship pod 6zgfv5w12xq9ox; prepared by 2026-12-02 ~20:55Z). RUN ONLY AFTER THE USER SAYS "开".
# = RESTORE_AFTER_RESTART_zh.md §8 / LAUNCH_PROPOSAL §0 with this pod's two differences:
#   NCCL_NVLS_ENABLE=0  (cuMulticastBindMem returns 401 on this host; 30-step gate passed with it)
#   KF_CPU_SETS="64-95;96-127"  (2-socket EPYC host, both GPUs on node1; the default sets pinned the ranks to the far socket)
# and no GPU_IGNORE_PIDS (no stuck process on this pod). MIX = make_mix_1t.py strict (no --launch-fallback, rc 0) on the data pod over the
# frozen launch set (LAUNCH_SET_FROZEN.txt), copied here as /opt/flag_setup/MIX_LAUNCH.txt. Every chunk in it must carry a reels_done marker
# (full md5 check) or nothing starts.
set -euo pipefail
export UV_CACHE_DIR=/opt/cache/uv PIP_CACHE_DIR=/opt/cache/pip HF_HOME=/opt/hf_home VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/virtualenv \
  XDG_CACHE_HOME=/opt/cache/xdg TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/datasets
export NCCL_NVLS_ENABLE=0 KF_CPU_SETS="64-95;96-127"
MIX=$(cat /opt/flag_setup/MIX_LAUNCH.txt); [ -n "$MIX" ]
miss=""; for c in $(echo "$MIX" | tr , '\n' | cut -d= -f1); do [ -f /opt/flag_setup/reels_done/$c.ok ] || miss="$miss $c"; done
[ -z "$miss" ] || { echo "NOT LAUNCHING - chunks not on this pod / not verified:$miss"; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "NOT LAUNCHING - GPU busy"; nvidia-smi; exit 1; }
OUT=/opt/pretrain_next/flagship_1t_run; [ -e $OUT ] && { echo "NOT LAUNCHING - $OUT exists (use RESUME=1 deliberately)"; exit 1; }
cd /opt/fd1t
BATCH=4M OUT=$OUT REELS=/opt/fd1t/reels_s1 MIX="$MIX" \
CFG=/opt/pretrain_next/epic15a19_20261129/configs/full_C_d3072_L26_e80x768k2.json \
STEPS=238419 DECAY_STEPS=35763 STOP_STEP=202656 LR=4e-4 EMB_LR=3e-4 RB_LR=3e-3 WARMUP=2000 SEED=20261130 \
SAVE_EVERY=1000 KF_VAL_DIR=/opt/fd1t/reels_s1/heldout_v1 EXTREME_GO=1 \
setsid nohup bash /opt/fd1t/code/fix_blockers/launch_1t/launch_extreme_v3_prod.1T.sh > $OUT.s1.log 2>&1 < /dev/null &
echo "launched pid $! at $(date -u +%FT%TZ); log $OUT.s1.log"
