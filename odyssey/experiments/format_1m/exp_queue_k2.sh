#!/bin/bash
# exp_queue_k.sh: the three knowledge arms, after arm C and its evals.
#   K1 FinePhrase cleaned (table/faq/tutorial) | K2 Nemotron-CC v2.1 Diverse-QA + extract_knowledge | K3 Fact-Seeking de-biased
# Each: 4M, 7001..7150 from the same step-7000 start and the same rows as arm A, 1 row in 20 replaced by the arm's rows (exp_entry.py v3),
# then the knowledge evals (eval_fast.sh, set k: np2 fast path, 4 parallel workers). Waits for EVAL_ARMS_GEN_DONE (arm C's evals finished) and for K*/rows.u16 (k_build.py).
set -u; E=/opt/exp; L=$E/queue.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
until grep -q QUEUE_R_DONE $E/queue.log 2>/dev/null; do sleep 60; done   # k2: after the router A/B
until grep -q K_BUILD_DONE $E/kdata/build.log 2>/dev/null; do sleep 60; done
for K in ${KARMS:-K1 K2 K3}; do
  R=$E/kdata/$K/rows.u16; [ -s $R ] || { say "$K: no rows, skipped"; continue; }
  say "$K start: $R $(stat -c %s $R) bytes"
  bash $E/run_exp_arm.sh $K 7150 64 1 $R; say "$K: $(tail -1 $E/runs/$K.log | cut -c1-200)"
  if ls $E/runs/$K/step_0007150.pt >/dev/null 2>&1; then TAG=$K NW=4 bash $E/eval_fast_v2.sh none "$K:k"; else say "$K: no checkpoint, no eval"; fi
done
say QUEUE_K_DONE
