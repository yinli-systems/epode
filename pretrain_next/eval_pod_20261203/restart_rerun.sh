#!/bin/bash
# restart_rerun.sh (EVAL pod; 2026-12-03 04:00Z): the queued step-1000 rerun (run_step_eval.sh 1000 avg8,mmlu5,gsm8k_cot8,cmmlu0) was
# started before HF_DATASETS_TRUST_REMOTE_CODE=1 (CMMLU needs it) was added; it is only waiting for a free GPU (no GPU work yet). Stop it
# (exact PIDs of that command line only, logged) and start it again with the fixed script. The running code group (v1, GPU3) is untouched.
D=/opt/flag_eval
for p in $(pgrep -f '^bash /opt/flag_eval/run_step_eval.sh 1000 avg8,mmlu5,gsm8k_cot8,cmmlu0$'); do
  echo "$(date -u +%FT%TZ) kill $p run_step_eval.sh 1000 avg8,mmlu5,gsm8k_cot8,cmmlu0 (restart with HF_DATASETS_TRUST_REMOTE_CODE)" >> $D/KILL_LOG.txt; kill $p; done
sleep 2; pgrep -f 'flag_eval.py .*step_0001000.pt' | while read p; do ps -o pid,args= -p $p | cut -c1-120; done
rmdir $D/gpu_lock/* 2>/dev/null; ls $D/gpu_lock
setsid nohup bash $D/run_step_eval.sh 1000 avg8,mmlu5,gsm8k_cot8,cmmlu0 > /dev/null 2>&1 < /dev/null &
sleep 2; tail -2 $D/results/step_0001000/progress.log
