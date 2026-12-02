#!/bin/bash
# replace the running auto_eval loop (exact PID) with the fixed one; move the failed s4000 result aside so it is re-scored
D=/opt/pretrain_next/dense1b_20261202; V=/opt/pretrain_next/evalsci/valsuite/main_v2_scores; P=1580317
case "$(tr '\0' ' ' < /proc/$P/cmdline)" in *auto_eval.sh*) kill $P; echo "$(date -u +%FT%TZ) auto_eval PID $P stopped (fix: skip test matched main_bpb.py in a traceback)" >> $D/KILL_LOG.txt ;; esac
mv $V/dense1b_s4000.main.json $V/dense1b_s4000.main.json.oom; mv $V/dense1b_s4000.log $V/dense1b_s4000.log.oom
mv $D/auto_eval.sh.new $D/auto_eval.sh
setsid nohup bash $D/auto_eval.sh >> $D/auto_eval.out 2>&1 < /dev/null &
echo restarted $!
