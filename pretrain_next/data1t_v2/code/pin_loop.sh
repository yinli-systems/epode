#!/bin/bash
# keep every data1t_v2 process on cores 128-255 at nice 19 (0-127 belong to the training-stack agents). Only our own processes (cmdline /opt/fd1t).
while [ ! -f /opt/fd1t/logs/pin_loop.stop ]; do
  for p in $(pgrep -f "/opt/fd1t"); do taskset -a -p -c 128-255 $p >/dev/null 2>&1; renice -n 19 -p $p >/dev/null 2>&1; done
  sleep 30
done
