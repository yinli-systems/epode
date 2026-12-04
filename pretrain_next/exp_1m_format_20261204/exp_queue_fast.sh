#!/bin/bash
# exp_queue_fast.sh. One queue, done by ~03:30 Dubai:
#  1 arm C's evals (eval_fast_v2, np2 fast path, 4 workers), a 13-test subset (no BBH / CMMLU / GSM8K-CoT / capability probe)  ~25 min
#  2 router A/B, 30 steps each, logs every 2 steps, no checkpoint: R1 prop gain 1e-3, R2 prop gain 3e-3; compare_router.py vs arm A on the
#    same rows (A = the flagship's sign rule)                                                                               ~2 x 24 min
#  3 knowledge arms K1 FinePhrase / K2 Nemotron-CC Diverse-QA+extract / K3 Fact-Seeking: 30 steps with 1 row in 4 replaced (~7,700
#    rows = 31M tokens of the candidate, the same amount as 150 steps at 1 in 20), checkpoint at 7030, then 5 knowledge tests. The three
#    share 75% of their rows and differ only in the candidate data, so they RANK the candidates (no plain 30-step control: no time)  ~3 x 31 min
set -u; E=/opt/exp; L=$E/queue.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
until grep -q "ARM_DONE armC" $E/runs/armC.log 2>/dev/null; do sleep 15; done
say "FASTQ 1: arm C evals"
TAG=main NW=4 KINDS="mcq_gen mc_leak mcq mmlu5_s0of3 mmlupro5_s0of4 mcq_many fresh_bpb avg7_0 mmlu_cloze5_s0of4 hellaswag0_s0of2 gsm8k5_hash stop_rep main_v2" \
  bash $E/eval_fast_v2.sh none "armC:full armA:full base7000:base"
say "FASTQ 2: router A/B"
for spec in R1:1e-3 R2:3e-3; do R=${spec%%:*}; G=${spec##*:}
  RB_MODE=prop RB_PLR=$G LOG_EVERY_OVERRIDE=2 bash $E/run_exp_arm_r.sh $R 7030 64 0; say "$R (prop $G): $(tail -1 $E/runs/$R.log | cut -c1-120)"
done
STEP_END=7030 /opt/te-venv/bin/python $E/compare_router.py R1 R2 > $E/eval/router_ab.out 2>&1
say "ROUTER_AB $(grep -E 'ROUTER_AB R[12]' $E/eval/router_ab.out | grep -o '"PASS": [a-z]*' | tr '\n' ' ')"
say "FASTQ 3: knowledge arms"
for K in K1 K2 K3; do
  FMT_EVERY_OVERRIDE=4 bash $E/run_exp_arm_r.sh $K 7030 64 1 $E/kdata/$K/rows.u16; say "$K: $(tail -1 $E/runs/$K.log | cut -c1-120)"
  ls $E/runs/$K/step_0007030.pt >/dev/null 2>&1 && TAG=$K NW=4 KINDS="mcq_gen fresh_bpb avg7_0 mmlu_cloze5_s0of4 hellaswag0_s0of2" bash $E/eval_fast_v2.sh none "$K:k"
done
say FASTQ_DONE
