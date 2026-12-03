#!/bin/bash
# stop_avg_gpu1.sh (EVAL pod; 2026-12-03 16:28Z). The avg2000_3000 eval started at 16:21:53 (after the 59 s averaging), a few seconds
# after the step-3000 run released GPU 1; the other project's scheduler started a vLLM job there at the same moment, so our worker and its
# job share GPU 1 (13 GB + 29.5 GB) and every one of our units there runs out of memory. Stop OUR GPU-1 worker, its eval process and its
# hold (exact PIDs, verified first, logged), release our GPU-1 lock, and leave GPU 1 to its job. Our GPU-0 worker keeps going; the failed
# units are re-run afterwards. Nothing of the other project is touched.
D=/opt/flag_eval; KL=$D/kills.log; W=3576994; H=3577008
EV=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | grep "$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1==1{print $2}')" | cut -d, -f1 | while read p; do ps -o args= -p $p | grep -q "flag_eval.py /opt/flag_eval/ckpt_avg/avg2000_3000.pt" && echo $p; done)
echo "worker $W: $(ps -o args= -p $W)"; echo "hold $H: $(ps -o args= -p $H)"; echo "eval on GPU1: $EV $(ps -o args= -p ${EV:-0} | cut -c1-100)"
ps -o args= -p $W | grep -q "run_step_eval.sh avg2000_3000" || { echo "worker PID mismatch - stop"; exit 1; }
ps -o args= -p $H | grep -q "gpu_hold.py $W" || { echo "hold PID mismatch - stop"; exit 1; }
for p in $W $EV $H; do
  kill $p 2>/dev/null && echo "$(date -u +%FT%TZ) KILL $p ($(ps -o args= -p $p 2>/dev/null | cut -c1-60)) our avg2000_3000 eval on GPU 1, sharing it with the other project's vLLM job" >> $KL
done
sleep 3; rmdir $D/gpu_lock/1 2>/dev/null && echo "released gpu_lock/1"
ls $D/gpu_lock/; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' '; echo
ls $D/results/step_avg2000_3000/claim | tr '\n' ' '; echo
