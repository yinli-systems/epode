#!/bin/bash
# Eval pod (2026-11-14): our serving runs after the vLLM queue: bf16 rerun with the positive control before and after the
# load matrix (job 6b), then FP8 decode weights (job 6c, EPODE_FP8=1, prefill stays bf16). usage: fm_ours_queue.sh <pid>
cd /opt/t18/fm
while kill -0 $1 2>/dev/null; do sleep 5; done
bash lockrun.sh /opt/t18/fm/r6b.log /opt/t18/fm/port5/fm_job6.sh epode_bf16_v2
EPODE_FP8=1 bash lockrun.sh /opt/t18/fm/r6c.log /opt/t18/fm/port5/fm_job6.sh epode_fp8
echo "$(date -u +%T) OURS_QUEUE done"
