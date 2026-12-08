#!/bin/bash
# 吞吐 A/B：micro32 bf16 / micro32 FP8(dense) ，各 50 步，KF_OPT17=2
D=/opt/pretrain_next/dense1b_20261202
exec flock -n /opt/pretrain_next/.gpu_lock bash -c "
bash $D/run_dense1b.sh b_m32_bf16 50 32 4 NOSAVE=1 KF_OPT17=2
bash $D/run_dense1b.sh b_m32_fp8 50 32 4 NOSAVE=1 KF_OPT17=2 FP8=dense
"
