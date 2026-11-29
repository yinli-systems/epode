#!/bin/bash
# LR sweep, 100 steps x 262k tokens (micro 4 x accum 16 x 4096), warmup 10, decay last 20; same data order (seed 17) for every run.
cd /opt/pretrain_next/saga_expand20b/code
for LR in 2e-4 6e-4 2e-3; do CKL=12 VAL=50 TWIN=50 ./train_probe.sh sw_D_lr$LR expand $LR 100 10 > ../logs/train_sw_D_lr$LR.log 2>&1; done
for LR in 2e-4 6e-4; do VAL=50 ./train_probe.sh sw_C_lr$LR control $LR 100 10 > ../logs/train_sw_C_lr$LR.log 2>&1; done
echo SWEEP_DONE > ../logs/sweep_done.txt
