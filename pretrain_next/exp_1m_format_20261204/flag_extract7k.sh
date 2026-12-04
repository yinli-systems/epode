#!/bin/bash
# flag_extract7k.sh (FLAGSHIP pod; 2026-12-04 20:30 Dubai, experiment 1M batch + format data on the experiment pod): the exact training
# rows the flagship reads at steps 7001..7200 (from the step-7000 rank-0 reels state), CPU only, nice 19, one process (training untouched),
# then shipped to /workspace/_exp7k_xfer_20261204 (ONE writer, health probe first, geesefs-safe rsync flags). Log /opt/exp7k/extract.log.
set -u; X=/opt/exp7k; L=$X/extract.log; mkdir -p $X/xfer
say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp
nice -n 19 /opt/te-venv/bin/python $X/inspect_shard.py /opt/pretrain_next/flagship_1t_run/step_0007000.pt.rank0.pt $X/shard7000_rank0.json > $X/inspect.out 2>&1
/opt/te-venv/bin/python -c "import json; s=json.load(open('$X/shard7000_rank0.json')); assert s['step']==7000, s['step']; json.dump(s['reels'], open('$X/reels_state_step7000.json','w'))"
say "inspect rc=$? step7000 state $(stat -c %s $X/reels_state_step7000.json) bytes"
cp /opt/rbias_20261204/flagship_mix.txt $X/flagship_mix.txt
XSTEP=7000 nice -n 19 /opt/te-venv/bin/python $X/extract_rows.py $X/reels_state_step7000.json $X/flagship_mix.txt 200 $X/xfer >> $L 2>&1
say "extract rc=$?"; cp $X/reels_state_step7000.json $X/xfer/
t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md >/dev/null; ms=$(( ($(date +%s%N)-t0)/1000000 ))
[ $ms -gt 5000 ] && { say "probe slow $ms ms, abort ship"; exit 1; }
mkdir -p /workspace/_exp7k_xfer_20261204
rsync -r --size-only --no-perms --no-owner --no-group --inplace $X/xfer/ /workspace/_exp7k_xfer_20261204/xfer/
say "ship rc=$? (probe $ms ms) SHIP_DONE"
