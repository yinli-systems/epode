#!/bin/bash
# Stage 1 on one GPU: full teacher generation (vLLM, 0.7 of the GPU) and, once its engine is up, the trainer smoke test
# (both models; the 3.3B part waits for the teacher to finish if memory is short), then the SFT mix build.
C=/opt/chat17; R=/opt/keyframe-v12-20261106/runs17/chat
CAPS="wc_en=24000,wc_zh=14000,oa=5887,mg_zh=10000,cq_zh=8000,emp_en=5300,emp_zh=7128,rw=3000,ident=336,math_t=34949,code_t=24000"
bash $R/run_teacher.sh v1 "$CAPS" --util 0.7 > $C/logs/teacher_v1.log 2>&1 &
until grep -aqE "GEN round 1|Traceback" $C/logs/teacher_v1.log || nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{exit !($1 > 185000)}'; do sleep 10; done; sleep 60
bash $R/smoke_sft.sh > $C/logs/smoke_sft.log 2>&1
wait
bash $R/build_mix.sh v1 v1 > $C/logs/build_mix_v1.log 2>&1
echo STAGE1_DONE
