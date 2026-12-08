#!/bin/bash
# eval_setup2.sh (EVAL pod; 2026-12-03 01:12Z): eval_setup.sh minus the venv (pushed from the flagship pod instead, /workspace is slow
# here): stop the running eval_setup.sh / its cp (exact PIDs, logged), then fetch the evaluation tars from /workspace as before.
set -u; S=/opt/eval_setup; L=$S/setup.log; say(){ echo "$(date -u +%T) $*" >> $L; }
for p in $(pgrep -f '^bash /opt/eval_setup/eval_setup.sh$') $(pgrep -f '^cp /workspace/newpod_backup_20261201/tar/venv_omnitide.tar.zst'); do
  a=$(ps -o args= -p $p 2>/dev/null) || continue; echo "$(date -u +%FT%TZ) kill $p ${a:0:100} (venv comes from the flagship pod)" >> $S/KILL_LOG.txt; kill $p; done
sleep 2; rm -f $S/venv_omnitide.tar.zst; say "eval_setup.sh stopped; venv will be pushed from the flagship pod"
B=/workspace/newpod_backup_20261201; E=$B/evals_tars_20261202
probe() { local s e; s=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null || return 1; e=$(date +%s%N); [ $(( (e - s) / 1000000 )) -lt 5000 ]; }
for n in dense1b_evals_scripts evalsci_nomodels eval_code_tasks_reports hf_home_hub_datasets hf_eval_datasets; do
  until probe; do sleep 60; done; f=$E/$n.tar.zst; m=$(grep " $n.tar.zst" $E/MD5SUMS | cut -c1-32)
  nice -n 10 cp $f $S/ && [ "$(md5sum < $S/$n.tar.zst | cut -c1-32)" = "$m" ] && zstd -dc $S/$n.tar.zst | tar -xpf - -C / && say "RESTORED $n" || say "FAIL $n"
done
say "SETUP2_DONE"
