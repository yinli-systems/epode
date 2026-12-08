#!/bin/bash
# after 18:00 UTC (pretraining launch done) let the fmt build workers use 12 CPUs (236-247) instead of 4 (236-239)
while [ "$(date -u +%H)" -lt 18 ]; do sleep 60; done
for p in $(pgrep -f "build_fmt_slices.py --worker"); do taskset -a -p -c 236-247 $p; done >> /opt/fd1t/synth/_logs/repin.log 2>&1
date -u >> /opt/fd1t/synth/_logs/repin.log
