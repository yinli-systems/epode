#!/bin/bash
# rebuild Items (src_items.py all), then launch the 14-worker build
set -e
cd /opt/fd1t/code/fmt_slices; L=/opt/fd1t/synth/_logs
nice -n 19 /opt/fd1t/venv/bin/python src_items.py all > $L/src_items3.log 2>&1
rm -f $L/build.pids; rm -rf /opt/fd1t/synth/_work/raw
bash run_full_build.sh 14 1.65e9 1.13e9 /opt/fd1t/synth/_work/raw
echo LAUNCHED >> $L/src_items3.log
