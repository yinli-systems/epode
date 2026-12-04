#!/bin/bash
# exp_prepare.sh (experiment pod; 2026-12-04): after exp_setup.sh. (1) single-B300 kit to /opt/extreme_1gpu_20261203; (2) the flagship
# rows for steps 7001..7200 from /workspace/_exp7k_xfer_20261204 (read only, probe) -> sparse reels /opt/exp/reels_s1, sha-verified step by
# step (build_sparse_reels.py) and for the 1M arm (verify_1m.py); (3) the test trainer copy + single-GPU entry with RBIAS_PRELOAD
# (make_rbias.py; default router rule = the flagship's). Log /opt/exp/prepare.log.
set -u; E=/opt/exp; L=$E/prepare.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv
[ -d /opt/extreme_1gpu_20261203 ] || cp -a /opt/SINGLE_B300_LOSSLESS_setup_20261204/extreme_1gpu_20261203 /opt/
say "kit: $(ls /opt/extreme_1gpu_20261203 | tr '\n' ' ')"
t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md >/dev/null; ms=$(( ($(date +%s%N)-t0)/1000000 ))
[ $ms -gt 5000 ] && { say "probe slow $ms ms, abort"; exit 1; }
mkdir -p $E/xfer && cp /workspace/_exp7k_xfer_20261204/xfer/* $E/xfer/ && say "fetched xfer $(du -sb $E/xfer | cut -f1) bytes (probe $ms ms)"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 /opt/te-venv/bin/python $E/build_sparse_reels.py $E/xfer $E/xfer/reels_state_step7000.json $E/reels_s1 >> $L 2>&1
say "build rc=$?"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 /opt/te-venv/bin/python $E/verify_1m.py $E/xfer $E/xfer/reels_state_step7000.json $E/reels_s1 >> $L 2>&1
say "verify_1m rc=$?"
/opt/te-venv/bin/python $E/make_rbias.py >> $L 2>&1; say "make_rbias rc=$?"
say PREPARE_DONE
