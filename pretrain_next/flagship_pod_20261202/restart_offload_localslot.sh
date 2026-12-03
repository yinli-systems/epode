#!/bin/bash
# restart_offload_localslot.sh (FLAGSHIP pod; 2026-12-03 01:00Z): install the local /opt/ws_slot.sh and restart the checkpoint offload
# daemon with local writer slots (no checkpoint exists yet, first at step 1000). Syntax-checked here (macOS bash has no coproc). Exact PID, logged.
set -u; S=/opt/flag_setup
bash -n $S/ckpt_retain_offload_flag.sh.new || { echo "SYNTAX_FAIL new offload script -> nothing changed"; exit 1; }
install -m 755 $S/ws_slot.sh.new /opt/ws_slot.sh && echo "ws_slot installed"
cp -p $S/ckpt_retain_offload_flag.sh $S/ckpt_retain_offload_flag.sh.bak_pre_localslot_20261203; cp $S/ckpt_retain_offload_flag.sh.new $S/ckpt_retain_offload_flag.sh
P=$(pgrep -f '^bash /opt/flag_setup/ckpt_retain_offload_flag.sh /opt/pretrain_next/flagship_1t_run$'); ps -o pid,etime,args -p ${P:-1} | cut -c1-100
echo "checkpoints now: $(ls /opt/pretrain_next/flagship_1t_run/ | grep -c '^step_')"
if [ "$(echo "$P" | grep -c .)" = 1 ]; then echo "$(date -u +%FT%TZ) kill $P ckpt_retain_offload_flag.sh (restart with local writer slots)" >> $S/KILL_LOG.txt; kill $P; sleep 2; fi
setsid nohup bash $S/ckpt_retain_offload_flag.sh /opt/pretrain_next/flagship_1t_run >> $S/ckpt_retain.out 2>&1 < /dev/null &
sleep 3; pgrep -af ckpt_retain_offload_flag.sh | grep -v pgrep | cut -c1-100; grep -n "coproc" $S/ckpt_retain_offload_flag.sh | cut -c1-120
