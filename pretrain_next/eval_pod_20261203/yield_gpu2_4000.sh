#!/bin/bash
# yield_gpu2_4000.sh (EVAL pod; 2026-12-04 01:16 Dubai). Step-4000 eval: our worker claimed GPU 2 at 21:13:50Z and the other project's
# scheduler started a vLLM job on GPU 2 at 21:13:51Z (before our 0.9 GiB hold was allocated), so both share GPU 2 (29.5 + 13.9 + 1.2 GB) and our
# units there would run out of memory (and could crowd its job). Stop OUR GPU-2 worker, its eval process and hold (exact PIDs, verified,
# logged), release our GPU-2 lock; then, when the main run ends, re-run only the missing units with RESUME=1. Nothing of the other project is touched.
D=/opt/flag_eval; KL=$D/kills.log; W=3909799; H=3910270; O=$D/results/step_0004000
EV=$(ps -eo pid=,ppid=,args= | awk -v w=$W '$2 == w && /flag_eval.py/ {print $1}' | head -1)   # the current eval child of our GPU-2 worker (it restarts on OOM)
for p in $W $H $EV; do echo "$p: $(ps -o args= -p $p | cut -c1-120)"; done
ps -o args= -p $W | grep -q "run_step_eval.sh 4000" || { echo "worker PID mismatch - stop"; exit 1; }
ps -o args= -p $H | grep -q "gpu_hold.py $W" || { echo "hold PID mismatch - stop"; exit 1; }
ps -o args= -p $EV | grep -q "flag_eval.py /opt/flag_eval/ckpt/step_0004000" || { echo "eval PID mismatch - stop"; exit 1; }
for p in $W $EV $H; do kill $p && echo "$(date -u +%FT%TZ) KILL $p ($(ps -o args= -p $p 2>/dev/null | cut -c1-60)) our step-4000 eval on GPU 2, shared with the other project's new vLLM job" >> $KL; done
sleep 3; rmdir $D/gpu_lock/2 2>/dev/null && echo "released gpu_lock/2"; ls $D/gpu_lock; ls $O/claim | tr '\n' ' '; echo
# after the main run: re-run the units that have no result (RESUME=1 skips finished units and the finished stop/rep + math probe)
nohup bash -c "until grep -q EVAL_DONE $O/progress.log; do sleep 20; done; RESUME=1 bash $D/run_step_eval.sh 4000 > /dev/null 2>&1; echo \$(date -u +%T) RESUME_4000_DONE >> $O/progress.log" > /dev/null 2>&1 < /dev/null &
echo "resume queued pid $!"
