#!/bin/bash
# L2: 64k ABF (theta_g 4e6) continued pretraining from the best ABF model; memory/throughput probe incl. 128k; long evals to 128k.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
until grep -q CPT2_DATA $L/logs/cpt2_data.log 2>/dev/null; do sleep 30; done
logmd "L2_PACK_START $(tail -1 $L/logs/cpt2_data.log | cut -c1-200)"
[ -f $L/data/pack_l2_64k/meta.json ] || $PY_TRAIN $L/code/lpack3.py $L/code/src_l2.json $L/data/pack_l2_64k --seq 65536 --workers 48 > $L/logs/pack_l2.log 2>&1
logmd "L2_PACKED $(grep PACKED $L/logs/pack_l2.log | head -1 | cut -c1-220)"
until grep -q "REEVAL_FT_DONE" /workspace/saga_loop/LOG.md; do sleep 30; done
B=$(python3 $L/code/best.py r10_cpt32 r11_chat r12_fix m2 2>/dev/null | head -1 | cut -d' ' -f1); BCK=$(ls -t $L/runs/$B/step_*.pt | head -1); logmd "L2 base = $B ($BCK)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LC_THETA_G=4000000
CK=24; logmd "L2 chosen ckpt_layers=24 (probes: 64k ckpt8/16 OOM, ckpt24 fits)"
EV_THETA_G=4000000 EV_MAXSEQ=131072 LC_SEQ=65536 LC_CKPT=$CK ACCUM=8 bash $L/code/train_eval4.sh l2_64k lc16k $BCK $L/data/pack_l2_64k 1200 1.2e-5 --save-every 400
logmd "L2_DONE"
CK2=$(ls -t $L/runs/l2_64k/step_*.pt | head -1)
$PY_TRAIN $L/code/lpack3.py $L/code/src_r13.json $L/data/pack_r13_16k --seq 16384 --workers 48 > $L/logs/pack_r13.log 2>&1
logmd "R13_PACKED $(grep PACKED $L/logs/pack_r13.log | head -1 | cut -c1-200)"
LC_THETA_G=4000000 EV_THETA_G=4000000 EV_MAXSEQ=131072 LC_SEQ=16384 LC_CKPT=8 bash $L/code/train_eval4.sh r13_fix lc16k $CK2 $L/data/pack_r13_16k 130 1e-5
logmd "R13_DONE"
