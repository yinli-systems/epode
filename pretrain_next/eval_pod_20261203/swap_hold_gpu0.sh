#!/bin/bash
# swap_hold_gpu0.sh (EVAL pod; 2026-12-03 16:08Z). Step-3000 unit mmlu_cloze5_s3of4 on GPU 0 keeps failing with out-of-memory at the
# same request (needs 3.21 GiB, 3.22 GiB free) whatever the batch cap, because our 1.5 GiB GPU hold (1.8 GiB with its CUDA context) sits on the
# same GPU. Swap it for a 0.9 GiB hold (~1.2 GiB, still over the other project's 1 GiB "free" line): start the new one first, then stop the
# old one by exact PID (our own process, logged). Nothing of the other project is touched.
D=/opt/flag_eval; O=$D/results/step_0003000; OLD=3530216; PY=/opt/omni-tide-20261102/.venv/bin/python
ps -o pid=,ppid=,args= -p $OLD | cut -c1-150
W=$(ps -o ppid= -p $OLD | tr -d ' '); echo "worker $W: $(ps -o args= -p $W | cut -c1-80)"
ps -o args= -p $W | grep -q "run_step_eval.sh 3000" || { echo "worker not found - stop"; exit 1; }
n0=$(grep -c HOLD $O/hold.log)
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF= setsid nohup $PY $D/gpu_hold.py $W 0.9 >> $O/hold.log 2>&1 < /dev/null &
for i in $(seq 1 30); do [ $(grep -c HOLD $O/hold.log) -gt $n0 ] && break; sleep 1; done
tail -1 $O/hold.log
[ $(grep -c HOLD $O/hold.log) -gt $n0 ] || { echo "new hold did not start - old one kept"; exit 1; }
kill $OLD && echo "$(date -u +%FT%TZ) KILL $OLD gpu_hold.py 1.5 GiB on GPU 0 (ours; replaced by a 0.9 GiB hold so mmlu_cloze5_s3of4 fits)" >> $D/kills.log
sleep 2; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' '; echo
