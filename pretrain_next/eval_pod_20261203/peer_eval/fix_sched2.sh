#!/bin/bash
# fix_sched2.sh (peer-eval pod; 2026-12-05 15:19Z): undo the second wrong restart (15:17:46Z, unpatched restart_sched.sh run on PID
# 856894 = Trinity-Mini's model subshell): stop the extra scheduler it started (budget 94%) and the ERNIE launch it made (GPU was at 265 of
# 268 GB), every PID checked first; then watch the two orphaned run_one.sh shells (Trinity 856896) and clear their share markers on exit.
L=/opt/peer_eval/KILL_LOG.txt; Q=/opt/peer_eval/logs/run_all.log
echo "$(date -u +%FT%TZ) CORRECTION: PID 856894 killed at 15:17:46Z was Trinity-Mini's model subshell, not a scheduler; its run_one.sh 856896 keeps running" >> $L
chk(){ local p=$1 want=$2 c; c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | tr -s ' '); case "$c" in $want) return 0;; esac; echo "skip $p: '$c'"; return 1; }
chk 1109563 "bash run_all_fast.sh*" && [ "$(ps -o ppid= -p 1109563 | tr -d ' ')" = 1109561 ] && kill 1109563 && echo "$(date -u +%FT%TZ) killed extra scheduler 1109563 (budget 94, started by the wrong restart)" >> $L
chk 1109688 "bash run_all_fast.sh*" && kill 1109688 && echo "$(date -u +%FT%TZ) killed ERNIE launch subshell 1109688" >> $L
chk 1109690 "bash /opt/peer_eval/run_one.sh peer_baidu__ERNIE*" && kill 1109690 && echo "$(date -u +%FT%TZ) killed ERNIE run_one.sh 1109690" >> $L
for p in $(pgrep -P 1109690 2>/dev/null) 1109691; do chk $p "/opt/peer_eval/venv/bin/python /opt/peer_eval/run_model.py peer_baidu__ERNIE*" || continue
  for e in $(pgrep -P $p); do chk $e "VLLM::EngineCore*" && kill $e && echo "$(date -u +%FT%TZ) killed ERNIE EngineCore $e" >> $L; done
  kill $p && echo "$(date -u +%FT%TZ) killed ERNIE run_model.py $p" >> $L; done
sleep 3; rm -f /opt/peer_eval/run_share/baidu__ERNIE-4.5-21B-A3B-Base-PT
( while kill -0 856896 2>/dev/null; do sleep 15; done
  m=arcee-ai__Trinity-Mini-Base; R=/opt/peer_eval/results/$m
  echo "$(date -u +%T) end $m rc=? groups $(ls $R/*.json 2>/dev/null | grep -v bpb.json | wc -l)/23 bpb $([ -s $R/bpb.json ] && echo yes || echo no) (orphan run, end line written by fix_sched2.sh)" >> $Q
  rm -f /opt/peer_eval/run_share/$m ) > /dev/null 2>&1 &
echo done
