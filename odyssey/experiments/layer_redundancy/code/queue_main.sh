#!/bin/bash
# The ONE queue of this workstream (2026-11-29 02:55 on): every GPU step via lockrun (shared lock + 30 s pause after release),
# one step at a time, so this line never holds more than one lock contender. usage: queue_main.sh STAGE...
#   stages: single (single-layer ablations), heal1eval (evals of heal_drop20_21_lr2e-4 + x24q gen ref), phase2 (greedy, multi, merges)
source /opt/pretrain_next/layer_redundancy/code/env.sh queue_main "$@"
cd $W/code
for st in "$@"; do
  echo "[$(date -u +%T)] STAGE $st"
  case $st in
    single) ./run_ablate.sh $W/results/ablate_single.jsonl $(ls $W/code/variants/single_*.json) ;;
    heal1eval) ./eval_ckpt.sh heal_drop20_21_lr2e-4 $W/ckpt/heal_drop20_21_lr2e-4_final.pt
               ./eval_gen.sh x24q_ref $X24Q; grep FULLEVAL_DONE $W/logs/gen_x24q_ref.log | cut -c1-200
               ./eval_gen.sh heal_drop20_21_lr2e-4 $W/ckpt/heal_drop20_21_lr2e-4_final.pt; grep FULLEVAL_DONE $W/logs/gen_heal_drop20_21_lr2e-4.log | cut -c1-200 ;;
    phase2) ./queue_phase2.sh ;;
    *) [ -x "$st" ] && ./$st || echo "unknown stage $st" ;;
  esac
done
echo QUEUE_MAIN_DONE "$@"
