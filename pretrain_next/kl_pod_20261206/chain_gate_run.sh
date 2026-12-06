#!/bin/bash
# chain_gate_run.sh (Mac; main 12-07 00:10 Dubai): wait for the reels copy (flagship push_data_kl.log PUSH_DATA_DONE), verify the 105 mix chunks
# on the new pod (bytes equal to the flagship's), run the 10-step gate, compare with the flagship log; only on GATE_PASS launch the long run.
F="ssh -o ConnectTimeout=20 -p ${POD_PORT} -i $HOME/.ssh/id_ed25519 root@${POD_IP}"; N="ssh -o ConnectTimeout=20 -p ${POD_PORT} -i $HOME/.ssh/id_ed25519 root@${POD_IP}"
until $F 'grep -q PUSH_DATA_DONE /opt/tmp/push_data_kl.log'; do sleep 120; done
$F 'grep -E "FAIL" /opt/tmp/push_data_kl.log' && { echo "COPY_FAILED"; exit 1; }
a=$($F 'cd /opt/fd1t/reels_s1 && du -sb $(cat /opt/tmp/kl_mix_chunks.txt) | sort -k2 | md5sum'); b=$($N 'cd /opt/fd1t/reels_s1 && du -sb $(cat /opt/kl/live_mix_16000.txt | tr "," "\n" | cut -d= -f1) | sort -k2 | md5sum')
[ "$a" = "$b" ] || { echo "REELS_SIZE_MISMATCH"; exit 1; }; echo "reels verified $(date -u +%T)"
$N 'cd /opt/kl && bash run_kl.sh gate; tail -2 run_gate.log; /opt/te-venv/bin/python gate_compare.py run_gate/log.jsonl flagship_log_16001_16020.jsonl | tee gate_result.txt'
$N 'grep -q GATE_PASS /opt/kl/gate_result.txt' || { echo "GATE_FAILED"; exit 1; }
$N 'cd /opt/kl && setsid nohup bash run_kl.sh run > run_launch.out 2>&1 < /dev/null & sleep 5; echo launched'
echo "RUN_LAUNCHED $(date -u +%T)"
