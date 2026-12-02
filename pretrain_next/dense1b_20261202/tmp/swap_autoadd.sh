#!/bin/bash
D=/opt/pretrain_next/dense1b_20261202; P=$(pgrep -f "bash $D/edu_autoadd.sh" | head -1)
case "$(tr '\0' ' ' < /proc/$P/cmdline)" in *edu_autoadd.sh*) kill $P; echo "$(date -u +%FT%TZ) edu_autoadd PID $P stopped (fix: use make_mix selection)" >> $D/KILL_LOG.txt ;; esac
sleep 2; mv $D/edu_autoadd.sh.new $D/edu_autoadd.sh; echo "$(date -u +%FT%TZ) watcher restarted with make_mix-based selection" >> $D/autoadd.log
setsid nohup bash $D/edu_autoadd.sh > $D/edu_autoadd.sh.out 2>&1 < /dev/null &
