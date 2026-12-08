#!/bin/bash
# run_finalize.sh - master13 decon over raw shards, then finalize into /opt/fd1t/synth/{fmt_follow,concise_reason}
set -e
cd /opt/fd1t/code/fmt_slices; L=/opt/fd1t/synth/_logs; W=/opt/fd1t/synth/_work
rm -rf $W/decon_scan
bash run_decon_master.sh $W/raw $W/decon_scan > $L/decon_master.log 2>&1
rm -rf /opt/fd1t/synth/fmt_follow /opt/fd1t/synth/concise_reason
taskset -c ${FMT_CPUS:-236-239} nice -n 19 /opt/fd1t/venv/bin/python finalize_fmt.py --raw $W/raw --decon $W/decon_scan --out /opt/fd1t/synth --val 2000 > $L/finalize.log 2>&1
echo FINALIZE_DONE >> $L/finalize.log
