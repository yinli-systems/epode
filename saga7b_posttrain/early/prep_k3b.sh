#!/bin/bash
source /opt/saga_loop/code/env.sh
$PY_TRAIN $L/code/build_k3b.py > $L/logs/prep_k3b.log 2>&1 || exit 1
$PY_TRAIN $L/code/lpack3.py $L/code/src_k3b.json $L/data/pack_k3b_tmp --seq 16384 --workers 24 > $L/logs/pack_k3b.log 2>&1
if [ -f $L/data/pack_k3b_tmp/meta.json ]; then rm -rf $L/data/pack_k3b_16k $L/data/pack_k3b_16k_val; mv $L/data/pack_k3b_tmp $L/data/pack_k3b_16k; mv $L/data/pack_k3b_tmp_val $L/data/pack_k3b_16k_val; fi
echo "PREP_K3B_DONE $(grep PACKED $L/logs/pack_k3b.log | head -1 | cut -c1-200)" >> $L/logs/prep_k3b.log
