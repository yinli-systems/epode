#!/bin/bash
# relay_b300_results.sh STEP (Mac; 2026-12-04 01:32 Dubai): when the B300 (pod vm9) has finished its share of a step's eval units,
# bring its unit JSONs + math-probe result to the eval pod (vm9 -> Mac -> eval pod, small tar.zst), merge them into results/step_NNNNNNN,
# wait for the eval pod's own run to finish, then append the complete row to SUMMARY.tsv and print the comparison.
cd /path/to/Epode-Saga7B/pretrain_next; STEP=$1; S=$(printf %07d $STEP); TMP=/tmp/scratch
for i in $(seq 1 120); do r=$(perl -e 'alarm 60; exec @ARGV' bash tools/p_vm9.sh "grep -c B300_UNITS_DONE /opt/ab100_20261203/b300_eval_$STEP.log" < /dev/null 2>/dev/null | tr -dc '0-9'); [ "${r:-0}" -ge 1 ] && break; sleep 60; done
perl -e 'alarm 120; exec @ARGV' bash tools/p_vm9.sh "cd /opt/flag_eval/results && tar -cf - step_$S/units/*.json math_probe_$STEP.json math_probe_$STEP.log 2>/dev/null | zstd -q -19 | base64 -w0; echo" < /dev/null | tr -d '\r\n ' | base64 -d > $TMP/b300_units_$STEP.tar.zst
ls -la $TMP/b300_units_$STEP.tar.zst; zstd -dc $TMP/b300_units_$STEP.tar.zst | tar -tf - | wc -l
bash tools/push_eval.sh $TMP/b300_units_$STEP.tar.zst /opt/flag_eval/b300_units_$STEP.tar.zst | cut -c1-8
perl -e 'alarm 120; exec @ARGV' bash tools/p_eval.sh "cd /opt/flag_eval/results && mkdir -p /opt/tmp/b300_$STEP && zstd -dc /opt/flag_eval/b300_units_$STEP.tar.zst | tar -C /opt/tmp/b300_$STEP -xf - && for f in /opt/tmp/b300_$STEP/step_$S/units/*.json; do b=\$(basename \$f); [ -s step_$S/units/\$b ] || cp \$f step_$S/units/\$b; done; cp -n /opt/tmp/b300_$STEP/math_probe_$STEP.* . ; echo \"\$(date -u +%T) $STEP rc=0 \$(grep MATHPROBE math_probe_$STEP.log | cut -c1-700) (B300)\" >> math_probe.log; ls step_$S/units/*.json | wc -l" < /dev/null
for i in $(seq 1 120); do r=$(perl -e 'alarm 60; exec @ARGV' bash tools/p_eval.sh "grep -c EVAL_DONE /opt/flag_eval/results/step_$S/progress.log" < /dev/null 2>/dev/null | tr -dc '0-9'); [ "${r:-0}" -ge 1 ] && break; sleep 60; done
perl -e 'alarm 200; exec @ARGV' bash tools/p_eval.sh "cd /opt/flag_eval && /opt/omni-tide-20261102/.venv/bin/python summarize_step.py results/step_$S $STEP >> results/SUMMARY.tsv; echo \"\$(date -u +%T) COMPLETE (A40 GPU0 + B300) \$(tail -1 results/SUMMARY.tsv)\" >> results/step_$S/progress.log; head -1 results/SUMMARY.tsv; tail -1 results/SUMMARY.tsv; timeout 90 /opt/omni-tide-20261102/.venv/bin/python compare_steps.py 3000 $STEP | head -22; grep \"$STEP rc\" results/math_probe.log | tail -1 | cut -c1-700; grep \"step $STEP rc\" results/stop_rep.log | tail -1 | cut -c1-500" < /dev/null
echo RELAY_DONE
