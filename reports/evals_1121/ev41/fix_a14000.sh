#!/bin/bash
# after the lm-eval queue: rerun the a14000 queues that died (gen hit CUDA OOM at 10:0x)
until grep -q QUEUE41_DONE /opt/ev41/run.log; do sleep 60; done
rm -f /opt/ev41/res_m41a14000/DONE
SHARED=1 bash /opt/ev41/eval41_score.sh m41a14000 /opt/ev41/ckpt/m41a14000.f16.pt
