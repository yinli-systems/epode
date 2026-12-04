#!/bin/bash
# ship_rows.sh (flagship pod; 2026-12-04 03:00 Dubai): copy the extracted step-4001..4220 training rows (1.85 GB, extract_rows.py) to
# /workspace/_rbias_xfer_20261204 for the B300 (both pods mount the volume). One writer, health probe first, geesefs-safe rsync flags.
set -u; L=/opt/rbias_20261204/ship.log
t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md >/dev/null; ms=$(( ($(date +%s%N)-t0)/1000000 ))
[ $ms -gt 5000 ] && { echo "$(date -u +%T) probe slow $ms ms, abort" >> $L; exit 1; }
mkdir -p /workspace/_rbias_xfer_20261204
rsync -r --size-only --no-perms --no-owner --no-group --inplace /opt/rbias_20261204/xfer/ /workspace/_rbias_xfer_20261204/xfer/
echo "$(date -u +%T) rc=$? probe $ms ms SHIP_DONE" >> $L
