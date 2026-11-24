#!/bin/bash
# waits for R2 pairs + R3 code, packs r23 mix @16k, trains from r1_lc, evals (train_eval2 handles waiting/eval)
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
until grep -q "R2_GEN_DONE" /workspace/saga_loop/LOG.md && grep -q "R3_CODE2_DONE" /workspace/saga_loop/LOG.md; do sleep 30; done
logmd "R23_PACK_START"
$PY_TRAIN $L/code/lpack.py $L/code/src_r23.json $L/data/pack_r23_16k --seq 16384 --workers 96 > $L/logs/pack_r23.log 2>&1
logmd "R23_PACKED $(grep PACKED $L/logs/pack_r23.log | head -1 | cut -c1-220)"
bash $L/code/train_eval2.sh r23_sft lc16k $L/runs/r1_lc/step_000300.pt $L/data/pack_r23_16k 600 2e-5
