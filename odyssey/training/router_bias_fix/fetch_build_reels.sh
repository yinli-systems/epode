#!/bin/bash
# fetch_build_reels.sh (pod vm9; 2026-12-04 03:10 Dubai): copy the extracted rows from /workspace (read only, probe first) to /opt and
# rebuild the flagship reels for steps 4001..4220 as sparse files, verified batch by batch against the flagship-side sha list.
set -u; W=/workspace/_rbias_xfer_20261204/xfer; D=/opt/rbias_20261204; L=$D/reels_build.log
t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md >/dev/null; ms=$(( ($(date +%s%N)-t0)/1000000 ))
[ $ms -gt 5000 ] && { echo "$(date -u +%T) probe slow $ms ms, abort" >> $L; exit 1; }
mkdir -p $D/xfer; cp $W/manifest.json $W/step_sha.json $W/index.npy $W/rows.u16 $D/xfer/ && echo "$(date -u +%T) fetched (probe $ms ms) $(du -sb $D/xfer | cut -f1) bytes" >> $L
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 /opt/te-venv/bin/python $D/build_sparse_reels.py $D/xfer $D/reels_state_step4000.json $D/reels_s1 >> $L 2>&1
echo "$(date -u +%T) rc=$? BUILD_DONE" >> $L
