#!/bin/bash
# exp_queue_fast2.sh. Replaces the rest of
# exp_queue_fast.sh (whose router arm R2 keeps running). Root cause of the indecisive early routers: router LR = 0.1 x 4e-4 = 4e-5, router rows
# still at their init norm after 8000 steps (Saga: 0.1 x 3e-3, rows grew 15x). Order:
#  1 wait for R2; routing-tie probe of arm A at 7150 (150 steps with the old rule: how much the old setting moves the margins)
#  2 decisiveness arms, both WITH R1's proportional bias (the rule we would deploy), 30 steps, logs every 2 steps, checkpoint at 7030:
#      D1 router LR x10 (0.1 -> 1.0 x lr = 4e-4)     D2 router LR x3 (0.3 x lr = 1.2e-4)       (test trainer copy rbias2)
#    each followed by router_tie_probe.py on its checkpoint; compare_router.py R1 R2 D1 D2 (oscillation, loss on the same rows, speed)
#  3 knowledge arms K1-K3, shortened to fit 04:00 Dubai: 20 steps with 1 row in 3 replaced (~6,800 rows = the same ~28M tokens), 4 tests
set -u; E=/opt/exp; L=$E/queue.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
TIE(){ local name=$1 ck=$2; HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRITON_CACHE_DIR=/opt/cache/triton CUDA_VISIBLE_DEVICES=0 \
       /opt/omni-tide-20261102/.venv/bin/python $E/router_tie_probe.py $ck /opt/flag_eval/full_C.json $E/eval/router_tie_$name.json > $E/eval/router_tie_$name.log 2>&1
       say "TIE $name $(grep ROUTERTIE $E/eval/router_tie_$name.log | cut -c1-500)"; }
until grep -q "ARM_DONE R2" $E/runs/R2.log 2>/dev/null; do sleep 15; done
say "R2: $(tail -1 $E/runs/R2.log | cut -c1-100)"
STEP_END=7030 /opt/te-venv/bin/python $E/compare_router.py R1 R2 > $E/eval/router_ab.out 2>&1; say "ROUTER_AB R1/R2 $(grep -E 'ROUTER_AB R[12]' $E/eval/router_ab.out | grep -o '"PASS": [a-z]*' | tr '\n' ' ')"
TIE armA7150 $E/runs/armA/step_0007150.pt
SHA=$(sha256sum /opt/pretrain_next/epic15a19_20261129/deepopt/code_owner/train_owner_generic_rbias2.py | cut -c1-64)
for spec in D1:1.0 D2:0.3; do D=${spec%%:*}; M=${spec##*:}
  say "$D start: prop bias 1e-3 + router LR mult $M"
  RB_MODE=prop RB_PLR=1e-3 KF_ROUTER_LR_MULT=$M LOG_EVERY_OVERRIDE=2 RBIAS_TRAINER_OVERRIDE=/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner/train_owner_generic_rbias2.py \
    RBIAS_TRAINER_SHA_OVERRIDE=$SHA bash $E/run_exp_arm_r2.sh $D 7030 64 1; say "$D: $(tail -1 $E/runs/$D.log | cut -c1-100)"
  grep -q "router_lr_mult" $E/runs/$D.log && say "$D $(grep -o '"event": "router_lr_mult", "mult": [0-9.]*' $E/runs/$D.log | head -1)"
  ls $E/runs/$D/step_0007030.pt >/dev/null 2>&1 && TIE $D $E/runs/$D/step_0007030.pt
done
STEP_END=7030 /opt/te-venv/bin/python $E/compare_router.py R1 R2 D1 D2 > $E/eval/router_ab2.out 2>&1
say "ROUTER_AB2 $(grep -E 'ROUTER_AB (R1|R2|D1|D2)' $E/eval/router_ab2.out | sed 's/ROUTER_AB //' | cut -c1-40 | tr '\n' ' ')"
say "FASTQ 3: knowledge arms (20 steps, 1 in 3)"
for K in K1 K2 K3; do
  FMT_EVERY_OVERRIDE=3 bash $E/run_exp_arm_r.sh $K 7020 64 1 $E/kdata/$K/rows.u16; say "$K: $(tail -1 $E/runs/$K.log | cut -c1-100)"
  ls $E/runs/$K/step_0007020.pt >/dev/null 2>&1 && TAG=$K NW=4 KINDS="mcq_gen fresh_bpb avg7_0 mmlu_cloze5_s0of4" bash $E/eval_fast_v2.sh none "$K:k"
done
say FASTQ_DONE
