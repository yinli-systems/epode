#!/bin/bash
# exp_queue_r.sh. Router-bias A/B BEFORE the K arms:
#   R1 = proportional rule, gain 1e-3   R2 = proportional rule, gain 3e-3 (same max step as the flagship's sign rule, small near balance)
#   bias += g * clamp((mean - load) / mean, -1, 1)   (test trainer copy train_owner_generic_rbias.py, KF_ROUTER_BIAS_MODE=prop)
# Each: 4M, 7001..7150 from step 7000, exactly arm A's rows (A = the flagship's sign rule). Then eval_fast_v2.sh set r (fresh / main_v2 BPB,
# MMLU cloze, avg7, HellaSwag) and compare_router.py (oscillation, extremes, loss on the same rows, speed). Waits for arm C's evals.
set -u; E=/opt/exp; L=$E/queue.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
until grep -q EVAL_ARMS_GEN_DONE $E/eval.log 2>/dev/null; do sleep 30; done
for spec in R1:1e-3 R2:3e-3; do R=${spec%%:*}; G=${spec##*:}
  say "$R start: router rule prop, gain $G"
  RB_MODE=prop RB_PLR=$G bash $E/run_exp_arm_r.sh $R 7150 64 1; say "$R: $(tail -1 $E/runs/$R.log | cut -c1-200)"
  grep -q '"mode": "prop"' $E/runs/$R.log || say "$R WARNING: router_bias_mode prop not found in the log"
  /opt/te-venv/bin/python $E/compare_router.py $R >> $E/eval/router_ab.out 2>&1; say "$R AB: $(grep "ROUTER_AB $R" $E/eval/router_ab.out | tail -1 | cut -c1-600)"
  if ls $E/runs/$R/step_0007150.pt >/dev/null 2>&1; then TAG=$R NW=4 bash $E/eval_fast_v2.sh none "$R:r"; fi
done
/opt/te-venv/bin/python $E/compare_router.py R1 R2 >> $E/eval/router_ab.out 2>&1
say "ROUTER_AB_FINAL $(grep -E 'ROUTER_AB R[12]' $E/eval/router_ab.out | tail -2 | grep -o '"PASS": [a-z]*' | tr '\n' ' ')"
say QUEUE_R_DONE
