#!/bin/bash
source /opt/saga_loop/code/env.sh
cd /opt/saga_loop && $PY_TRAIN -I code/dl_k3.py > $L/logs/prep_k3.log 2>&1
$PY_TRAIN $L/code/build_k3.py >> $L/logs/prep_k3.log 2>&1
$PY_TRAIN $L/code/lpack3.py $L/code/src_k3.json $L/data/pack_k3_16k --seq 16384 --workers 32 > $L/logs/pack_k3.log 2>&1
echo "PREP_K3_DONE $(grep PACKED $L/logs/pack_k3.log | head -1 | cut -c1-200)" >> $L/logs/prep_k3.log
