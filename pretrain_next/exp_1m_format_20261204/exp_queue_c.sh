#!/bin/bash
# exp_queue_c.sh: arm C again with the fixed exp_entry.py (v2, meta-path
# hook; v1 was stopped by the integration contract at start), then the evals for base7000 / armA / armC (arm B was stopped early, no ckpt).
set -u; E=/opt/exp; L=$E/queue.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
FMT=$E/fmt/v2/rows.u16
mv $E/runs/armC.log $E/runs/armC_fail1_contract.log 2>/dev/null
say "armC rerun (exp_entry v2) with $FMT -> $(readlink -f $FMT) $(stat -c %s $FMT) bytes"
bash $E/run_exp_arm.sh armC 7150 64 1 $FMT; say "armC: $(tail -1 $E/runs/armC.log | cut -c1-200)"
if ls $E/runs/armC/step_0007150.pt >/dev/null 2>&1; then say QUEUE_C_DONE; else say "QUEUE_C_FAIL: no armC checkpoint"; fi
cd $E && ARMS="base7000 armA armC" setsid nohup bash eval_arms_v2.sh >> eval_v2.out 2>&1 < /dev/null &
cd $E && ARMS="base7000 armA armC" setsid nohup bash eval_arms_gen.sh >> eval_gen.out 2>&1 < /dev/null &
