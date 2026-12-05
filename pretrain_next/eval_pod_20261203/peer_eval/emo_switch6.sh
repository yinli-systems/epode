#!/bin/bash
# emo_switch6.sh (peer-eval pod; 2026-12-05 ~22:12 Dubai): emo_switch5 killed the share-0.12 Preanneal gated_run 30 s after it had
# already started its run (PID 1647806, loaded fine, avg8 at ~1,580 requests/s). Keep that run; cancel the duplicate share-0.14 Preanneal
# start still waiting on the lock (1649583 + its flock child), and watch 1647806 in place of its dead gated_run (end line + marker).
cd /opt/peer_eval
p=1649583; c=$(tr "\0" " " < /proc/$p/cmdline 2>/dev/null)
case "$c" in *"gated_run.sh 39 allenai__StdMoE_1b14b_1T_Preanneal "*) kids=$(cat /proc/$p/task/*/children 2>/dev/null)
  kill $p && echo "$(date -u +%FT%TZ) kill $p (duplicate Preanneal gated start, waiting on lock; the share-0.12 run 1647806 is already running): $c" | cut -c1-300 >> KILL_LOG.txt && echo "killed $p"
  for k in $kids; do [ "$(tr "\0" " " < /proc/$k/cmdline 2>/dev/null)" = "flock 9 " ] && kill $k && echo "$(date -u +%FT%TZ) kill $k (its flock 9 child)" >> KILL_LOG.txt && echo "killed flock $k"; done;;
*) echo "SKIP $p: $c";; esac
m=allenai__StdMoE_1b14b_1T_Preanneal
setsid nohup bash -c "while kill -0 1647806 2>/dev/null; do sleep 20; done; echo \"\$(date -u +%T) end $m (share 0.12, watched) groups \$(ls results/$m/*.json 2>/dev/null | grep -v bpb.json | wc -l)/23 bpb \$([ -s results/$m/bpb.json ] && echo yes || echo no)\" >> logs/run_hf_queue3.log; rm -f run_share/$m" > /dev/null 2>&1 < /dev/null &
echo watcher started
