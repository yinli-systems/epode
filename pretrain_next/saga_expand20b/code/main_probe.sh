#!/bin/bash
# Main probe + control + evals, one after another (GPU is used by one job at a time).
# usage: main_probe.sh D_LR CTRL_LR STEPS
cd /opt/pretrain_next/saga_expand20b/code
DLR=$1; CLR=$2; ST=$3; W=/opt/pretrain_next/saga_expand20b
export KF_VAL_EXCLUDE=$W/results/heldout_overlap_v2.json
CKL=12 VAL=100 TWIN=100 SAVE=1 ./train_probe.sh main_D_lr$DLR expand $DLR $ST 30 > ../logs/train_main_D_lr$DLR.log 2>&1
VAL=100 SAVE=1 ./train_probe.sh main_C_lr$CLR control $CLR $ST 30 > ../logs/train_main_C_lr$CLR.log 2>&1
printf '{"spec": %s, "delta": "%s", "src": "/opt/saga_import/x24q/x24q.f16.pt"}\n' "$(cat spec_D.json)" $W/ckpt/main_D_lr${DLR}_delta.pt > virt_main_D.json
printf '{"full_bf16": "%s"}\n' $W/ckpt/main_C_lr${CLR}_bf16.pt > virt_main_C.json
./eval_fastmc.sh main_D $PWD/virt_main_D.json
./eval_fastmc.sh main_C $PWD/virt_main_C.json
./eval_gen.sh x24q_ref /opt/saga_import/x24q/x24q.f16.pt
./eval_gen.sh main_D $PWD/virt_main_D.json
./eval_gen.sh main_C $PWD/virt_main_C.json
echo MAIN_DONE > ../logs/main_done.txt
