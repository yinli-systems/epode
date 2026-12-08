#!/bin/bash
# avg_first_20261206.sh: pause the sequential base finisher (bash 2561401/2561404,
# Note python 2562462; done groups are kept, the base runs resume later with the same group list) and give the whole B300 to the
# averaged checkpoint 9912000: b300_step_eval.sh with NPAR=6 fills every missing unit and re-runs the probes. Exact PIDs, logged.
cd /opt/peer_eval; L=/opt/flag_eval/results/avg_and_bases.log; say(){ echo "$(date -u +%T) $*" >> $L; }
for spec in "2561401:bases_finish_seq_20261206.sh" "2561404:bases_finish_seq_20261206.sh" "2562462:run_model_hf.py peer_epode__note_base"; do
  p=${spec%%:*}; pat=${spec#*:}; c=$(tr "\0" " " < /proc/$p/cmdline 2>/dev/null)
  case "$c" in *"$pat"*) kill $p && echo "$(date -u +%FT%TZ) kill $p (evaluate the merged model first; base finisher paused): $(echo $c | cut -c1-100)" >> KILL_LOG.txt && echo "killed $p";; *) echo "SKIP $p";; esac; done
sleep 15; say "AVG_FIRST start (NPAR=6)"
cd /opt/flag_eval; NPAR=6 bash b300_step_eval.sh 9912000 >> $L 2>&1; say "AVG_FIRST_DONE"
