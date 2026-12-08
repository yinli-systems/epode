#!/bin/bash
# rearm_16000_math.sh: replace the armed step-16000 switch (PID 3765682,
# waiting, nothing done yet) by the same script with MIX = batch 1 + math batch (math_en_c000 0.014%, zh_math_c000 0.005%). Exact-PID kill, logged.
D=/opt/flag_setup/restart_16000; cd $D
grep -q "checkpoint_shards_staged\", \"step\": 16000" /opt/pretrain_next/flagship_1t_run/log.jsonl && { echo "16000 already reached - not re-arming"; exit 1; }
ps -o args= -p 3765682 | grep -q "switch_at_16000.sh" || { echo "armed switch 3765682 not found"; exit 1; }
kill 3765682 && echo "$(date -u +%FT%TZ) kill 3765682 switch_at_16000.sh (waiting; re-armed with MIX_batch1_qform_math.txt)" >> /opt/flag_setup/KILL_LOG.txt
sleep 1; echo "$(date -u +%FT%TZ) RE-ARM: previous waiter 3765682 stopped; new MIX = MIX_batch1_qform_math.txt (+math_en_c000 0.014%, zh_math_c000 0.005%)" >> switch.log
MIX=$D/MIX_batch1_qform_math.txt MIX_SHA=0e62b90ab99ad9ae72ebcf7eea1f945df128727e6bdf5d4949e29e57dd343c3f setsid nohup ./switch_at_16000.sh > switch_launch_math.out 2>&1 < /dev/null &
sleep 3; ps -o pid,args -p $! ; tail -2 switch.log
